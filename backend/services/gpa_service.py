"""GPA/CGPA computation, shared by the GPA page and the study assistant."""
from collections import defaultdict

from sqlalchemy.orm import Session

from backend.app.models import Mark, Subject

GRADE_MAP = [
    (90, "O", 10), (80, "A+", 9), (70, "A", 8), (60, "B+", 7),
    (50, "B", 6), (40, "C", 5), (0, "F", 0),
]


def percentage_to_grade(pct):
    for threshold, letter, point in GRADE_MAP:
        if pct >= threshold:
            return {"letter": letter, "point": point}
    return {"letter": "F", "point": 0}


class GPAService:
    def get_cgpa(self, db: Session, student_id: int) -> dict:
        """Published marks only. All assessments of a subject in a semester are
        added together first, so each subject's credits count once."""
        rows = (
            db.query(Mark, Subject)
            .join(Subject, Subject.id == Mark.subject_id)
            .filter(Mark.student_id == student_id, Mark.published.is_(True))
            .order_by(Mark.semester, Subject.code)
            .all()
        )
        totals = {}
        for mark, subject in rows:
            entry = totals.setdefault((mark.semester, subject.id), [0.0, 0.0, subject])
            entry[0] += mark.marks_obtained
            entry[1] += mark.max_marks

        by_semester = defaultdict(list)
        for (semester, _), (obtained, maximum, subject) in totals.items():
            if maximum == 0:
                continue
            pct = obtained / maximum * 100
            grade = percentage_to_grade(pct)
            by_semester[semester].append({
                "name": subject.name,
                "credits": subject.credits,
                "percentage": round(pct, 1),
                "grade": grade["letter"],
                "points": grade["point"],
            })

        semesters = []
        all_credits = all_points = 0
        for semester in sorted(by_semester):
            subjects = by_semester[semester]
            credits = sum(s["credits"] for s in subjects)
            points = sum(s["points"] * s["credits"] for s in subjects)
            semesters.append({
                "semester": semester,
                "sgpa": round(points / credits, 2) if credits else 0,
                "credits": credits,
                "subjects": subjects,
            })
            all_credits += credits
            all_points += points

        return {
            "cgpa": round(all_points / all_credits, 2) if all_credits else 0,
            "total_credits": all_credits,
            "semesters": semesters,
        }


gpa_service = GPAService()
