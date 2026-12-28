"""Auth routes: login, demo sign-in, register, refresh, profile."""
from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from backend.app.crud import create_student, get_student_by_username
from backend.app.database import get_db
from backend.app.models import Admin, Faculty, Student
from backend.core.config import get_settings
from backend.core.demo_login import DEMO_PASSWORD, DEMO_STUDENT, DEMO_USERNAME, demo_login_allowed
from backend.core.public_demo import refresh_if_due
from backend.core.ratelimit import limiter, login_limit
from backend.core.security import (
    create_access_token,
    create_refresh_token,
    decode_token,
    get_current_student,
    verify_password,
)

router = APIRouter(tags=["Auth"])

class LoginRequest(BaseModel):
    username: str
    password: str
    role: str = None

class RegisterRequest(BaseModel):
    username: str = Field(min_length=3, max_length=64)
    email: str = Field(max_length=254)
    password: str = Field(min_length=8, max_length=128)
    full_name: str = Field(min_length=2, max_length=120)

class RefreshRequest(BaseModel):
    refresh_token: str

def _session(subject: str, role: str, entity_id: int, user: dict) -> dict:
    claims = {"sub": subject, "role": role, "entity_id": entity_id}
    return {"access_token": create_access_token(claims), "refresh_token": create_refresh_token(claims), "role": role, "user": user}

def _student_session(student: Student) -> dict:
    return _session(student.username, "student", student.id, {"id": student.id, "name": student.full_name, "department": student.department})

@router.get("/demo")
def demo_status():
    """What the sign-in page should offer."""
    settings = get_settings()
    return {"enabled": settings.PUBLIC_DEMO, "reset_hours": settings.DEMO_RESET_HOURS, "registration_open": settings.ALLOW_REGISTRATION}

@router.post("/demo/login")
@limiter.limit(login_limit)
def demo_sign_in(request: Request, db: Session = Depends(get_db)):
    """Sign in as the sample student without a password (public demo only)."""
    if not get_settings().PUBLIC_DEMO:
        raise HTTPException(404, "The demo sign-in is not switched on")
    refresh_if_due(db)
    student = db.query(Student).filter(Student.username == DEMO_STUDENT).first()
    if not student:
        raise HTTPException(503, "The sample data is not ready yet. Try again in a moment.")
    return _student_session(student)

@router.post("/login")
@limiter.limit(login_limit)
def login(data: LoginRequest, request: Request, db: Session = Depends(get_db)):
    # Test sign-in (off by default, this computer only; see core/demo_login.py)
    demo = (
        data.username == DEMO_USERNAME
        and data.password == DEMO_PASSWORD
        and demo_login_allowed(get_settings().DEMO_LOGIN, request.client.host if request.client else None, request.headers)
    )

    # Try student
    username = DEMO_STUDENT if demo else data.username
    user = db.query(Student).filter(Student.username == username).first()
    if user and (demo or verify_password(data.password, user.hashed_password)):
        return _student_session(user)

    # Try faculty
    fac = db.query(Faculty).filter(Faculty.username == data.username).first()
    if fac and fac.hashed_password and verify_password(data.password, fac.hashed_password):
        role = "hod" if fac.designation and "HOD" in fac.designation.upper() else "faculty"
        return _session(fac.username, role, fac.id, {"id": fac.id, "name": fac.name, "department": fac.department})

    # Try admin
    adm = db.query(Admin).filter(Admin.username == data.username).first()
    if adm and verify_password(data.password, adm.hashed_password):
        return _session(adm.username, "admin", adm.id, {"id": adm.id, "name": adm.full_name})

    raise HTTPException(status_code=401, detail="Invalid credentials")

@router.post("/register")
@limiter.limit(login_limit)
def register(data: RegisterRequest, request: Request, db: Session = Depends(get_db)):
    if not get_settings().ALLOW_REGISTRATION:
        raise HTTPException(403, "Registration is closed. Ask your college office for an account.")
    if get_student_by_username(db, data.username):
        raise HTTPException(400, "Username already exists")
    student = create_student(db, data.username, data.email, data.password, data.full_name)
    token = create_access_token({"sub": student.username, "role": "student", "entity_id": student.id})
    return {"access_token": token, "role": "student", "user": {"id": student.id, "name": student.full_name}}

@router.post("/refresh")
@limiter.limit(login_limit)
def refresh_token(data: RefreshRequest, request: Request):
    payload = decode_token(data.refresh_token)
    if not payload or payload.get("type") != "refresh":
        raise HTTPException(401, "Invalid refresh token")
    new_token = create_access_token({"sub": payload["sub"], "role": payload["role"], "entity_id": payload["entity_id"]})
    return {"access_token": new_token}

@router.get("/student/me")
def student_profile(student=Depends(get_current_student)):
    return {"id": student.id, "username": student.username, "full_name": student.full_name, "email": student.email, "department": student.department, "semester": student.semester, "merit_points": student.merit_points, "merit_tier": student.merit_tier, "batch_year": student.batch_year, "section": student.section, "roll_number": student.roll_number}
