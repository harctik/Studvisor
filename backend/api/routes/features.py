"""All campus feature routes in one file — complaints, notifications, merit, timetable, analytics, assignments, exams, syllabus, notes, polls, events, announcements, faculty, lost-found, achievements, leaderboard."""
from collections import defaultdict
from typing import Literal, Optional

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field
from sqlalchemy import func
from sqlalchemy.orm import Session

from backend.app.database import get_db
from backend.app.models import (
    Achievement,
    Announcement,
    Assignment,
    AssignmentSubmission,
    Complaint,
    Event,
    EventRSVP,
    ExamSchedule,
    Faculty,
    LostFound,
    MeritLog,
    Note,
    Notification,
    Poll,
    PollOption,
    PollVote,
    Student,
    Subject,
    SyllabusTopic,
    TimetableSlot,
)
from backend.core.periods import PERIODS
from backend.core.security import (
    get_current_student,
    get_current_user,
    get_optional_student_id,
    require_role,
)

# Create all routers
complaint_router = APIRouter(prefix="/complaints", tags=["Complaints"])
notification_router = APIRouter(prefix="/notifications", tags=["Notifications"])
merit_router = APIRouter(prefix="/merit", tags=["Merit"])
timetable_router = APIRouter(prefix="/timetable", tags=["Timetable"])
analytics_router = APIRouter(prefix="/analytics", tags=["Analytics"])
assignment_router = APIRouter(prefix="/assignments", tags=["Assignments"])
exam_router = APIRouter(prefix="/exams", tags=["Exams"])
syllabus_router = APIRouter(prefix="/syllabus", tags=["Syllabus"])
notes_router = APIRouter(prefix="/notes", tags=["Notes"])
poll_router = APIRouter(prefix="/polls", tags=["Polls"])
event_router = APIRouter(prefix="/events", tags=["Events"])
announcement_router = APIRouter(prefix="/announcements", tags=["Announcements"])
faculty_router = APIRouter(prefix="/faculty", tags=["Faculty Directory"])
lost_found_router = APIRouter(prefix="/lost-found", tags=["Lost & Found"])
achievement_router = APIRouter(prefix="/achievements", tags=["Achievements"])
leaderboard_router = APIRouter(prefix="/leaderboard", tags=["Leaderboard"])
peer_matching_router = APIRouter(prefix="/peer-matching", tags=["Peer Matching"])

# ─── PEER MATCHING ──────────────────────────────────────────────────────────
@peer_matching_router.get("/matches")
async def find_matches(student=Depends(get_current_student), db: Session = Depends(get_db)):
    """Students who score well in the subjects where this student averages under 50%."""
    from backend.app.models import Mark, Subject

    # Weak subjects: published marks averaging under 50%
    marks = db.query(Mark).filter(Mark.student_id == student.id, Mark.published.is_(True)).all()
    subject_marks = defaultdict(list)
    for m in marks:
        subject_marks[m.subject_id].append(m.marks_obtained / m.max_marks * 100)

    weak_subjects = []
    for sid, pcts in subject_marks.items():
        if sum(pcts)/len(pcts) < 50:
            subj = db.query(Subject).filter(Subject.id == sid).first()
            if subj: weak_subjects.append(subj.name)

    if not weak_subjects:
        return {"matches": [], "message": "You are performing great in all subjects! You can be a mentor."}

    # Find other students who are strong in these subjects
    potential_matches = []
    for ws_name in weak_subjects:
        subj = db.query(Subject).filter(Subject.name == ws_name).first()
        if not subj: continue

        strong_students = db.query(Student.full_name, Student.department, func.avg(Mark.marks_obtained/Mark.max_marks*100).label("avg_score"))\
            .join(Mark, Mark.student_id == Student.id)\
            .filter(Mark.subject_id == subj.id, Mark.published.is_(True), Student.id != student.id)\
            .group_by(Student.id)\
            .having(func.avg(Mark.marks_obtained/Mark.max_marks*100) >= 80)\
            .limit(3).all()

        for s in strong_students:
            potential_matches.append({
                "name": s.full_name,
                "department": s.department,
                "strong_in": ws_name,
                "expertise_level": "Expert" if s.avg_score >= 90 else "Advanced",
                "match_reason": f"They scored {s.avg_score:.0f}% in {ws_name}."
            })

    return {"weak_subjects": weak_subjects, "matches": potential_matches[:10]}

# ─── COMPLAINTS ──────────────────────────────────────────────────────────────
@complaint_router.get("/")
def list_complaints(student=Depends(get_current_student), db: Session = Depends(get_db)):
    items = db.query(Complaint).filter(Complaint.student_id == student.id).order_by(Complaint.created_at.desc()).all()
    return {"complaints": [{"id": c.id, "title": c.title, "category": c.category, "urgency": c.urgency, "status": c.status, "response": c.admin_response} for c in items]}

class ComplaintCreate(BaseModel):
    title: str = Field(min_length=3, max_length=160)
    description: str = Field(min_length=3, max_length=2000)
    category: str = Field(default="general", max_length=40)
    urgency: Literal["Low", "Medium", "High"] = "Medium"

@complaint_router.post("/")
def create_complaint(data: ComplaintCreate, student=Depends(get_current_student), db: Session = Depends(get_db)):
    from backend.services.sentiment_service import sentiment_service
    analysis = sentiment_service.analyze(data.description)

    # A strongly negative description raises the urgency
    urgency = data.urgency
    if analysis["sentiment"] == "Negative" and analysis["score"] > 0.8:
        urgency = "High"

    c = Complaint(
        student_id=student.id,
        title=data.title,
        description=data.description,
        category=data.category,
        urgency=urgency,
    )
    db.add(c)
    db.commit()
    return {"message": "Complaint submitted", "id": c.id, "urgency": urgency}

# ─── NOTIFICATIONS ───────────────────────────────────────────────────────────
@notification_router.get("/")
def list_notifs(student=Depends(get_current_student), db: Session = Depends(get_db)):
    notifs = db.query(Notification).filter(Notification.user_id == student.id).order_by(Notification.created_at.desc()).limit(50).all()
    return {"notifications": [{"id": n.id, "title": n.title, "body": n.body, "type": n.type, "read": n.read_at is not None, "created_at": str(n.created_at)} for n in notifs]}

# ─── MERIT ───────────────────────────────────────────────────────────────────
@merit_router.get("/my")
def my_merit(student=Depends(get_current_student), db: Session = Depends(get_db)):
    logs = db.query(MeritLog).filter(MeritLog.student_id == student.id).order_by(MeritLog.created_at.desc()).all()
    return {"points": student.merit_points, "tier": student.merit_tier, "history": [{"points": l.points, "reason": l.reason, "date": str(l.created_at)} for l in logs]}

# ─── TIMETABLE ───────────────────────────────────────────────────────────────
@timetable_router.get("/")
def get_timetable(student=Depends(get_current_student), db: Session = Depends(get_db)):
    slots = db.query(TimetableSlot).filter(TimetableSlot.semester == student.semester).order_by(TimetableSlot.day, TimetableSlot.hour).all()
    result = []
    for s in slots:
        subj = db.query(Subject).filter(Subject.id == s.subject_id).first()
        fac = db.query(Faculty).filter(Faculty.id == s.faculty_id).first()
        start, end = PERIODS.get(s.hour, (None, None))
        result.append({"day": s.day, "hour": s.hour, "start": start, "end": end, "subject": subj.name if subj else "?", "code": subj.code if subj else "?", "faculty": fac.name if fac else "?", "room": s.room})
    return {"timetable": result}

@timetable_router.post("/generate")
def generate_timetable(semester: int, section: str, _=Depends(require_role("admin")), db: Session = Depends(get_db)):
    """Build a section's timetable without teacher or room clashes."""
    from backend.services.timetable_service import conflict_resolver
    count = conflict_resolver.generate_timetable(db, semester, section)
    return {"message": f"Successfully generated {count} slots for {section} (Semester {semester})"}

# ─── ANALYTICS ───────────────────────────────────────────────────────────────
@analytics_router.get("/predict-cgpa")
def predict_cgpa(target_pct: float = 80, student=Depends(get_current_student), db: Session = Depends(get_db)):
    from backend.services.gpa_service import percentage_to_grade
    grade = percentage_to_grade(target_pct)
    return {"target_percentage": target_pct, "projected_grade": grade["letter"], "projected_grade_point": grade["point"], "note": f"If you score {target_pct}% in all remaining subjects"}

# ─── ASSIGNMENTS ─────────────────────────────────────────────────────────────
@assignment_router.get("/")
def list_assignments(student=Depends(get_current_student), db: Session = Depends(get_db)):
    assignments = db.query(Assignment).order_by(Assignment.due_date.desc()).all()
    submissions = {s.assignment_id for s in db.query(AssignmentSubmission).filter(AssignmentSubmission.student_id == student.id).all()}
    return {"assignments": [{"id": a.id, "title": a.title, "description": a.description, "due_date": a.due_date, "max_marks": a.max_marks, "submitted": a.id in submissions} for a in assignments]}

@assignment_router.post("/{aid}/submit")
def submit_assignment(aid: int, student=Depends(get_current_student), db: Session = Depends(get_db)):
    if not db.query(Assignment).filter(Assignment.id == aid).first():
        raise HTTPException(404, "Assignment not found")
    existing = db.query(AssignmentSubmission).filter(AssignmentSubmission.assignment_id == aid, AssignmentSubmission.student_id == student.id).first()
    if existing: raise HTTPException(400, "Already submitted")
    db.add(AssignmentSubmission(assignment_id=aid, student_id=student.id))
    db.commit()
    return {"message": "Assignment submitted"}

# ─── EXAMS ───────────────────────────────────────────────────────────────────
@exam_router.get("/")
def list_exams(db: Session = Depends(get_db)):
    exams = db.query(ExamSchedule).order_by(ExamSchedule.exam_date).all()
    result = []
    for e in exams:
        subj = db.query(Subject).filter(Subject.id == e.subject_id).first()
        result.append({"id": e.id, "subject": subj.name if subj else "?", "type": e.exam_type, "date": e.exam_date, "time": e.start_time, "venue": e.venue})
    return {"exams": result}

@exam_router.get("/upcoming")
def upcoming_exams(db: Session = Depends(get_db)):
    from datetime import datetime, timedelta
    today = datetime.now().strftime("%Y-%m-%d")
    week = (datetime.now() + timedelta(days=7)).strftime("%Y-%m-%d")
    exams = db.query(ExamSchedule).filter(ExamSchedule.exam_date >= today, ExamSchedule.exam_date <= week).all()
    result = []
    for e in exams:
        subj = db.query(Subject).filter(Subject.id == e.subject_id).first()
        result.append({"subject": subj.name if subj else "?", "type": e.exam_type, "date": e.exam_date, "venue": e.venue})
    return {"upcoming": result}

# ─── SYLLABUS ────────────────────────────────────────────────────────────────
@syllabus_router.get("/")
def get_syllabus(student=Depends(get_current_student), db: Session = Depends(get_db)):
    subjects = db.query(Subject).filter(Subject.semester == student.semester).all()
    result = []
    for s in subjects:
        topics = db.query(SyllabusTopic).filter(SyllabusTopic.subject_id == s.id).order_by(SyllabusTopic.unit).all()
        result.append({"subject": s.name, "code": s.code, "topics": [{"unit": t.unit, "name": t.name, "hours": t.hours} for t in topics]})
    return {"syllabus": result}

# ─── NOTES ───────────────────────────────────────────────────────────────────
@notes_router.get("/")
def list_notes(_=Depends(get_current_user), db: Session = Depends(get_db)):
    notes = db.query(Note).order_by(Note.created_at.desc()).limit(50).all()
    return {"notes": [{"id": n.id, "title": n.title, "file_url": n.file_url, "helpful": n.helpful_count, "not_helpful": n.not_helpful_count} for n in notes]}

@notes_router.post("/{nid}/rate")
def rate_note(nid: int, helpful: bool = True, _=Depends(get_current_user), db: Session = Depends(get_db)):
    note = db.query(Note).filter(Note.id == nid).first()
    if not note: raise HTTPException(404, "Note not found")
    if helpful: note.helpful_count += 1
    else: note.not_helpful_count += 1
    db.commit()
    return {"message": "Rated"}

# ─── POLLS ───────────────────────────────────────────────────────────────────
@poll_router.get("/")
def list_polls(student_id: Optional[int] = Depends(get_optional_student_id), db: Session = Depends(get_db)):
    polls = db.query(Poll).order_by(Poll.created_at.desc()).limit(20).all()
    voted = {}
    if student_id:
        voted = {v.poll_id: v.option_id for v in db.query(PollVote).filter(PollVote.student_id == student_id).all()}
    result = []
    for p in polls:
        options = db.query(PollOption).filter(PollOption.poll_id == p.id).all()
        result.append({"id": p.id, "question": p.question, "voted_option_id": voted.get(p.id), "options": [{"id": o.id, "text": o.option_text, "votes": o.vote_count} for o in options]})
    return {"polls": result}

@poll_router.post("/{pid}/vote")
def vote(pid: int, option_id: int, student=Depends(get_current_student), db: Session = Depends(get_db)):
    existing = db.query(PollVote).filter(PollVote.poll_id == pid, PollVote.student_id == student.id).first()
    if existing: raise HTTPException(400, "Already voted")
    option = db.query(PollOption).filter(PollOption.id == option_id, PollOption.poll_id == pid).first()
    if not option: raise HTTPException(404, "Option not found")
    db.add(PollVote(poll_id=pid, student_id=student.id, option_id=option_id))
    option.vote_count += 1
    db.commit()
    return {"message": "Vote recorded"}

# ─── EVENTS ──────────────────────────────────────────────────────────────────
@event_router.get("/")
def list_events(student_id: Optional[int] = Depends(get_optional_student_id), db: Session = Depends(get_db)):
    going = set()
    if student_id:
        going = {r.event_id for r in db.query(EventRSVP).filter(EventRSVP.student_id == student_id).all()}
    return {"events": [{"id": e.id, "title": e.title, "description": e.description, "date": e.event_date, "venue": e.venue, "rsvped": e.id in going} for e in db.query(Event).order_by(Event.event_date.desc()).all()]}

@event_router.post("/{eid}/rsvp")
def rsvp(eid: int, student=Depends(get_current_student), db: Session = Depends(get_db)):
    if not db.query(Event).filter(Event.id == eid).first():
        raise HTTPException(404, "Event not found")
    if db.query(EventRSVP).filter(EventRSVP.event_id == eid, EventRSVP.student_id == student.id).first():
        raise HTTPException(400, "Already RSVP'd")
    db.add(EventRSVP(event_id=eid, student_id=student.id))
    db.commit()
    return {"message": "RSVP confirmed"}

# ─── ANNOUNCEMENTS ──────────────────────────────────────────────────────────
@announcement_router.get("/")
def list_announcements(db: Session = Depends(get_db)):
    return {"announcements": [{"id": a.id, "title": a.title, "content": a.content, "scope": a.target_scope, "date": str(a.created_at)} for a in db.query(Announcement).order_by(Announcement.created_at.desc()).limit(20).all()]}

# ─── FACULTY DIRECTORY ───────────────────────────────────────────────────────
@faculty_router.get("/directory")
def faculty_directory(_=Depends(get_current_user), db: Session = Depends(get_db)):
    return {"faculty": [{"id": f.id, "name": f.name, "department": f.department, "designation": f.designation, "subjects": f.subjects_teaching, "cabin": f.cabin, "email": f.email} for f in db.query(Faculty).filter(Faculty.is_active.is_(True)).order_by(Faculty.name).all()]}

# ─── LOST & FOUND ────────────────────────────────────────────────────────────
@lost_found_router.get("/")
def list_lost_found(db: Session = Depends(get_db)):
    return {"items": [{"id": i.id, "item": i.item_name, "description": i.description, "type": i.type, "location": i.location, "status": i.status, "date": str(i.created_at)} for i in db.query(LostFound).order_by(LostFound.created_at.desc()).limit(30).all()]}

class LostFoundCreate(BaseModel):
    item_name: str = Field(min_length=2, max_length=120)
    description: Optional[str] = Field(default=None, max_length=1000)
    category: Optional[str] = Field(default=None, max_length=40)
    type: Literal["lost", "found"] = "lost"
    location: Optional[str] = Field(default=None, max_length=120)

@lost_found_router.post("/")
def report_item(data: LostFoundCreate, student=Depends(get_current_student), db: Session = Depends(get_db)):
    item = LostFound(student_id=student.id, **data.model_dump())
    db.add(item)
    db.commit()
    return {"message": "Item reported", "id": item.id}

# ─── ACHIEVEMENTS ────────────────────────────────────────────────────────────
@achievement_router.get("/my")
def my_achievements(student=Depends(get_current_student), db: Session = Depends(get_db)):
    achs = db.query(Achievement).filter(Achievement.student_id == student.id).order_by(Achievement.earned_at.desc()).all()
    return {"achievements": [{"badge": a.badge_name, "xp": a.xp, "earned": str(a.earned_at)} for a in achs]}

# ─── LEADERBOARD ─────────────────────────────────────────────────────────────
@leaderboard_router.get("/")
def leaderboard(_=Depends(get_current_user), db: Session = Depends(get_db)):
    students = db.query(Student).filter(Student.is_active.is_(True)).order_by(Student.merit_points.desc()).limit(25).all()
    return {"leaderboard": [{"rank": i+1, "name": s.full_name, "department": s.department, "points": s.merit_points, "tier": s.merit_tier} for i, s in enumerate(students)]}
