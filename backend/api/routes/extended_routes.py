"""Placement, Courses, Internships, Campus Modules, WebSocket, Export, Admin Analytics."""
import asyncio
import csv
import io
import json
import logging
from datetime import date
from typing import Dict, List, Optional

from fastapi import APIRouter, Depends, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import StreamingResponse
from sqlalchemy.orm import Session

from backend.app.database import get_db
from backend.app.models import (
    Attendance,
    AuditLog,
    CourseEnrollment,
    Internship,
    PlacementApplication,
    PlacementDrive,
    Subject,
)
from backend.core.security import decode_token, get_current_student, get_optional_student_id, require_role
from backend.services.gpa_service import gpa_service

logger = logging.getLogger("Studvisor.routes")

# ─── PLACEMENT ───────────────────────────────────────────────────────────────
placement_router = APIRouter(prefix="/placement", tags=["Placement"])

def _closed(drive) -> bool:
    last = drive.last_date_apply or drive.drive_date
    return drive.status != "Open" or bool(last and last < date.today().isoformat())


@placement_router.get("/drives")
def list_drives(student_id: Optional[int] = Depends(get_optional_student_id), db: Session = Depends(get_db)):
    applied = {}
    if student_id:
        applied = {a.drive_id: a.status for a in db.query(PlacementApplication).filter(PlacementApplication.student_id == student_id).all()}
    drives = db.query(PlacementDrive).order_by(PlacementDrive.drive_date).all()
    return {"drives": [{"id": d.id, "company": d.company_name, "role": d.role_title, "package": d.package_lpa, "min_cgpa": d.eligibility_cgpa, "date": d.drive_date, "apply_by": d.last_date_apply, "description": d.description, "closed": _closed(d), "application_status": applied.get(d.id)} for d in drives]}

@placement_router.post("/apply/{drive_id}")
def apply(drive_id: int, student=Depends(get_current_student), db: Session = Depends(get_db)):
    drive = db.query(PlacementDrive).filter(PlacementDrive.id == drive_id).first()
    if not drive: raise HTTPException(404, "Drive not found")
    if db.query(PlacementApplication).filter(PlacementApplication.drive_id == drive_id, PlacementApplication.student_id == student.id).first():
        raise HTTPException(400, "Already applied")
    if _closed(drive):
        raise HTTPException(400, "Applications for this drive are closed")
    cgpa = gpa_service.get_cgpa(db, student.id)["cgpa"]
    if cgpa and drive.eligibility_cgpa and cgpa < drive.eligibility_cgpa:
        raise HTTPException(400, f"This drive needs a CGPA of {drive.eligibility_cgpa}; yours is {cgpa}")
    db.add(PlacementApplication(drive_id=drive_id, student_id=student.id))
    db.commit()
    return {"message": f"Applied to {drive.company_name}"}

@placement_router.get("/my-applications")
def my_apps(student=Depends(get_current_student), db: Session = Depends(get_db)):
    apps = db.query(PlacementApplication).filter(PlacementApplication.student_id == student.id).all()
    result = []
    for a in apps:
        d = db.query(PlacementDrive).filter(PlacementDrive.id == a.drive_id).first()
        result.append({"drive_id": a.drive_id, "company": d.company_name if d else "?", "role": d.role_title if d else "?", "status": a.status})
    return {"applications": result}

# ─── COURSES ─────────────────────────────────────────────────────────────────
courses_router = APIRouter(prefix="/courses", tags=["Courses"])

@courses_router.get("/available")
def available(student=Depends(get_current_student), db: Session = Depends(get_db)):
    subjects = db.query(Subject).filter(Subject.semester == student.semester).all()
    enrolled = {e.subject_id for e in db.query(CourseEnrollment).filter(CourseEnrollment.student_id == student.id, CourseEnrollment.status == "Enrolled").all()}
    return {"subjects": [{"id": s.id, "code": s.code, "name": s.name, "credits": s.credits, "enrolled": s.id in enrolled} for s in subjects]}

@courses_router.post("/enroll")
def enroll(subject_id: int, student=Depends(get_current_student), db: Session = Depends(get_db)):
    subj = db.query(Subject).filter(Subject.id == subject_id).first()
    if not subj: raise HTTPException(404, "Subject not found")
    if db.query(CourseEnrollment).filter(CourseEnrollment.student_id == student.id, CourseEnrollment.subject_id == subject_id, CourseEnrollment.status == "Enrolled").first():
        raise HTTPException(400, "Already enrolled")
    # The academic year starts in June
    today = date.today()
    start = today.year if today.month >= 6 else today.year - 1
    db.add(CourseEnrollment(student_id=student.id, subject_id=subject_id, semester=student.semester, academic_year=f"{start}-{start + 1}"))
    db.commit()
    return {"message": f"Enrolled in {subj.name}"}

# ─── INTERNSHIPS ─────────────────────────────────────────────────────────────
internships_router = APIRouter(prefix="/internships", tags=["Internships"])

@internships_router.get("/my")
def my_internships(student=Depends(get_current_student), db: Session = Depends(get_db)):
    interns = db.query(Internship).filter(Internship.student_id == student.id).all()
    return {"internships": [{"id": i.id, "company": i.company_name, "role": i.role, "stipend": i.stipend, "status": i.status} for i in interns]}

# ─── CAMPUS MODULES (Clubs, Hostel, Transport, Scholarships, DM) ────────────
campus_router = APIRouter(tags=["Campus"])

@campus_router.get("/clubs")
def clubs(db: Session = Depends(get_db)):
    return {"clubs": []}  # Populated via seed

@campus_router.get("/hostel/my-room")
def my_room(student=Depends(get_current_student)):
    return {"room": None}

@campus_router.get("/transport/routes")
def bus_routes(db: Session = Depends(get_db)):
    return {"routes": []}

@campus_router.get("/scholarships")
def scholarships(db: Session = Depends(get_db)):
    return {"scholarships": []}

@campus_router.get("/messages/inbox")
def inbox(student=Depends(get_current_student)):
    return {"messages": []}

# ─── WEBSOCKET ───────────────────────────────────────────────────────────────
websocket_router = APIRouter(tags=["WebSocket"])

class ConnectionManager:
    def __init__(self):
        self.active: Dict[int, List[WebSocket]] = {}
    def connect(self, ws: WebSocket, uid: int):
        self.active.setdefault(uid, []).append(ws)
    def disconnect(self, ws: WebSocket, uid: int):
        if uid in self.active: self.active[uid] = [w for w in self.active[uid] if w != ws]
    async def send_to_user(self, uid: int, data: dict):
        for ws in self.active.get(uid, []):
            try: await ws.send_json(data)
            except Exception: logger.warning("Dropped a websocket message for user %s", uid, exc_info=True)

manager = ConnectionManager()

WS_AUTH_TIMEOUT_SECONDS = 10


async def _ws_authenticated(ws: WebSocket, uid: int) -> bool:
    """The first frame must be {"type": "auth", "token": <student access token for uid>}.

    The token travels in a frame rather than the URL so it stays out of access logs.
    Student, faculty and admin ids overlap, so only student tokens are accepted.
    """
    try:
        message = json.loads(await asyncio.wait_for(ws.receive_text(), WS_AUTH_TIMEOUT_SECONDS))
    except (asyncio.TimeoutError, ValueError, KeyError):
        return False
    if not isinstance(message, dict) or message.get("type") != "auth" or not isinstance(message.get("token"), str):
        return False
    payload = decode_token(message["token"]) or {}
    return (payload.get("type"), payload.get("role"), payload.get("entity_id")) == ("access", "student", uid)


@websocket_router.websocket("/ws/{uid}")
async def ws_endpoint(ws: WebSocket, uid: int):
    await ws.accept()
    try:
        if not await _ws_authenticated(ws, uid):
            await ws.close(code=1008)
            return
        manager.connect(ws, uid)
        await ws.send_json({"type": "auth_ok"})
        while True:
            try:
                message = json.loads(await ws.receive_text())
            except (ValueError, KeyError):
                continue
            if isinstance(message, dict) and message.get("type") == "ping":
                await ws.send_json({"type": "pong"})
    except WebSocketDisconnect:
        pass
    finally:
        manager.disconnect(ws, uid)

# ─── EXPORT ──────────────────────────────────────────────────────────────────
export_router = APIRouter(prefix="/export", tags=["Export"])

@export_router.get("/attendance/csv")
def export_attendance(student=Depends(get_current_student), db: Session = Depends(get_db)):
    records = db.query(Attendance).filter(Attendance.student_id == student.id).all()
    output = io.StringIO()
    w = csv.writer(output)
    w.writerow(["Date", "Hour", "Subject ID", "Status"])
    for r in records: w.writerow([r.date, r.hour, r.subject_id, r.status])
    output.seek(0)
    return StreamingResponse(output, media_type="text/csv", headers={"Content-Disposition": "attachment; filename=attendance.csv"})

# ─── ADMIN ANALYTICS ────────────────────────────────────────────────────────
admin_analytics_router = APIRouter(prefix="/admin/analytics", tags=["Admin Analytics"])

@admin_analytics_router.get("/at-risk-students")
def at_risk(_=Depends(require_role("admin")), db: Session = Depends(get_db)):
    from backend.services.predictive_service import predictive_service
    return {"data": predictive_service.batch_risk_assessment(db)}

@admin_analytics_router.get("/audit-logs")
def audit_logs(_=Depends(require_role("admin")), db: Session = Depends(get_db)):
    logs = db.query(AuditLog).order_by(AuditLog.timestamp.desc()).limit(100).all()
    return {"logs": [{"actor": l.actor_username, "action": l.action, "resource": l.resource_type, "time": str(l.timestamp)} for l in logs]}
