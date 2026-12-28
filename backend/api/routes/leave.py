"""Leave management routes."""
from datetime import date, timedelta
from typing import Literal

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from backend.app.database import get_db
from backend.app.models import LeaveRequest
from backend.core.security import get_current_student

router = APIRouter(prefix="/leave", tags=["Leave"])

LIMITS = {"Medical": 15, "Personal": 10, "OD": 20, "Other": 5}  # days
MAX_DAYS = 30
MAX_BACKDATE = timedelta(days=30)


class LeaveCreate(BaseModel):
    leave_type: Literal["Medical", "Personal", "OD", "Other"]
    from_date: date
    to_date: date
    reason: str = Field(min_length=3, max_length=500)


def day_count(leave) -> int:
    """Calendar days a request covers, both ends included."""
    try:
        return (date.fromisoformat(leave.to_date) - date.fromisoformat(leave.from_date)).days + 1
    except ValueError:
        return 1

@router.get("/requests")
def my_leaves(student=Depends(get_current_student), db: Session = Depends(get_db)):
    leaves = db.query(LeaveRequest).filter(LeaveRequest.student_id == student.id).order_by(LeaveRequest.applied_on.desc()).all()
    return {"leaves": [{"id": l.id, "type": l.leave_type, "from": l.from_date, "to": l.to_date, "reason": l.reason, "status": l.status} for l in leaves]}

@router.post("/requests")
def apply_leave(data: LeaveCreate, student=Depends(get_current_student), db: Session = Depends(get_db)):
    if data.to_date < data.from_date:
        raise HTTPException(400, "The end date is before the start date")
    if (data.to_date - data.from_date).days + 1 > MAX_DAYS:
        raise HTTPException(400, f"One request can cover at most {MAX_DAYS} days")
    if data.from_date < date.today() - MAX_BACKDATE:
        raise HTTPException(400, "Leave that started more than 30 days ago has to go through the office")
    overlap = db.query(LeaveRequest).filter(
        LeaveRequest.student_id == student.id,
        LeaveRequest.status != "Rejected",
        LeaveRequest.from_date <= data.to_date.isoformat(),
        LeaveRequest.to_date >= data.from_date.isoformat(),
    ).first()
    if overlap:
        raise HTTPException(400, "You already have a request for some of these dates")
    leave = LeaveRequest(student_id=student.id, leave_type=data.leave_type, from_date=data.from_date.isoformat(), to_date=data.to_date.isoformat(), reason=data.reason)
    db.add(leave)
    db.commit()
    return {"message": "Leave applied", "id": leave.id}

@router.delete("/requests/{leave_id}")
def withdraw_leave(leave_id: int, student=Depends(get_current_student), db: Session = Depends(get_db)):
    leave = db.query(LeaveRequest).filter(LeaveRequest.id == leave_id, LeaveRequest.student_id == student.id, LeaveRequest.status == "Pending").first()
    if not leave: raise HTTPException(404, "Leave not found or already actioned")
    db.delete(leave)
    db.commit()
    return {"message": "Leave withdrawn"}

@router.get("/balance")
def leave_balance(student=Depends(get_current_student), db: Session = Depends(get_db)):
    approved = db.query(LeaveRequest).filter(LeaveRequest.student_id == student.id, LeaveRequest.status.in_(["Faculty_Approved", "HOD_Approved", "Approved"])).all()
    used = dict.fromkeys(LIMITS, 0)
    for leave in approved:
        used[leave.leave_type if leave.leave_type in used else "Other"] += day_count(leave)
    return {"balance": {k: {"used": used[k], "limit": limit, "remaining": max(limit - used[k], 0)} for k, limit in LIMITS.items()}}
