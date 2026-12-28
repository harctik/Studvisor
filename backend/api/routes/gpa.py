"""GPA and CGPA routes."""

from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from backend.app.database import get_db
from backend.core.security import get_current_student
from backend.services.gpa_service import gpa_service

router = APIRouter(prefix="/gpa", tags=["GPA"])


@router.get("/cgpa")
def cgpa(student=Depends(get_current_student), db: Session = Depends(get_db)):
    return gpa_service.get_cgpa(db, student.id)


@router.get("/semester/{sem}")
def semester_gpa(sem: str, student=Depends(get_current_student), db: Session = Depends(get_db)):
    result = gpa_service.get_cgpa(db, student.id)
    for semester in result["semesters"]:
        if str(semester["semester"]) == sem:
            return {"semester": sem, "sgpa": semester["sgpa"], "subjects": semester["subjects"]}
    return {"semester": sem, "sgpa": 0, "subjects": []}
