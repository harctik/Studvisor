"""
Rule-based study assistant.

Questions are matched to intents with regular expressions and answered from the
student's own records. Replies are Markdown; the client renders tables and lists.
"""
import re
from collections import defaultdict
from datetime import date

from sqlalchemy.orm import Session

from backend.app.models import Attendance, ExamSchedule, LeaveRequest, Mark, Student, Subject
from backend.services.gpa_service import gpa_service, percentage_to_grade

TARGET = 75

# ─── INTENT DETECTION ───────────────────────────────────────────────────────

INTENT_PATTERNS = {
    "greeting": r"\b(hi|hello|hey|good morning|good evening)\b",
    "attendance_overall": r"\b(overall attendance|total attendance|my attendance|attendance percentage)\b",
    "attendance_subject": r"\b(subject.?wise|per subject|each subject|individual subject)\b",
    "bunk_check": r"\b(how many.*(miss|bunk|skip)|can i (miss|bunk|skip)|safe to (bunk|miss|skip))\b",
    "reach_75": r"\b(reach 75|get to 75|need.*attend.*75|recover attendance|classes needed)\b",
    "marks": r"\b(my marks|show marks|what are my marks|internal marks|cia marks)\b",
    "cgpa": r"\b(cgpa|cumulative|overall gpa|my gpa)\b",
    "sgpa": r"\b(sgpa|semester gpa|this semester gpa)\b",
    "best_subject": r"\b(best subject|strongest|highest marks|top subject)\b",
    "weakest_subject": r"\b(weakest|worst subject|lowest marks|struggling|need improvement)\b",
    "eligibility": r"\b(eligib\w*|can i (still )?write|allowed to write|exam eligibility)\b",
    "profile": r"\b(my profile|who am i|my details|about me|my info)\b",
    "leave_status": r"\b(leave status|my leaves|pending leave|leave request)\b",
    "exam_schedule": r"\b(exam schedule|upcoming exam|next exam|when.*exam)\b",
    "help": r"\b(help|what can you do|capabilities|commands)\b",
    "thank": r"\b(thank|thanks|thx|appreciate)\b",
    "frustrated": r"\b(cant understand|hate|give up|impossible|stressed|overwhelmed|too hard|failing)\b",
}


def detect_intent(message: str) -> str:
    lowered = message.lower().strip()
    for intent, pattern in INTENT_PATTERNS.items():
        if re.search(pattern, lowered):
            return intent
    return "unknown"


# ─── EMOTION DETECTION ───────────────────────────────────────────────────────

FRUSTRATION_PATTERN = re.compile(
    r"\b(hate|frustrat(ed|ing)|annoyed|fed up|give up|giving up|too hard|impossible|"
    r"(can'?t|cannot) understand)\b"
)


def detect_emotion(message: str) -> str:
    """Stage 1 of emotion-aware system. Uses SentimentService for robust detection."""
    from backend.services.sentiment_service import sentiment_service
    analysis = sentiment_service.analyze(message)

    if analysis["is_distress"]:
        return "distressed"

    # "is_toxic" is a moderation threshold (three or more flagged words), so on its own
    # it misses ordinary frustration such as "I hate this subject".
    lowered = message.lower().replace("’", "'")
    if analysis["is_toxic"] or FRUSTRATION_PATTERN.search(lowered):
        return "frustrated"

    anxious_words = ["stressed", "worried", "anxious", "nervous", "scared", "overwhelmed", "panic"]
    positive_words = ["great", "awesome", "happy", "excited", "love", "amazing", "perfect"]

    if any(w in lowered for w in anxious_words):
        return "anxious"
    if any(w in lowered for w in positive_words):
        return "positive"
    return "neutral"


# ─── DATA HELPERS ────────────────────────────────────────────────────────────

def _cell(value) -> str:
    """Keep stored text from breaking a Markdown table row."""
    return str(value).replace("|", "/").replace("\n", " ")


def _by_subject(db: Session, student: Student) -> list:
    """[(subject name, present, total)], lowest attendance first."""
    counts = defaultdict(lambda: [0, 0])
    for r in db.query(Attendance).filter(Attendance.student_id == student.id).all():
        counts[r.subject_id][1] += 1
        if r.status == "P":
            counts[r.subject_id][0] += 1

    names = {s.id: s.name for s in db.query(Subject).filter(Subject.id.in_(list(counts))).all()}
    rows = [(names.get(sid, "?"), present, total) for sid, (present, total) in counts.items()]
    return sorted(rows, key=lambda row: (row[1] / row[2], row[0]))


def _percent(present: int, total: int) -> float:
    return round(present / total * 100, 1) if total else 0


def _can_miss(present: int, total: int) -> int:
    """Classes that can be missed in a row while staying at or above the target."""
    return max(0, (present * 100) // TARGET - total)


def _must_attend(present: int, total: int) -> int:
    """Classes to attend in a row to get back to the target."""
    short = TARGET * total - 100 * present
    return 0 if short <= 0 else -(-short // (100 - TARGET))


def _published_marks(db: Session, student: Student) -> list:
    return (
        db.query(Mark, Subject)
        .join(Subject, Subject.id == Mark.subject_id)
        .filter(Mark.student_id == student.id, Mark.published.is_(True))
        .order_by(Mark.semester, Subject.code, Mark.id)
        .all()
    )


# ─── RESPONSE GENERATORS ────────────────────────────────────────────────────

def handle_greeting(student: Student) -> str:
    return (
        f"Hello {student.full_name}. Ask me about your attendance, marks, CGPA, "
        "upcoming exams or leave requests."
    )


def handle_help() -> str:
    return """Questions I can answer from your records:

- **Attendance**: "What is my attendance?", "Subject-wise attendance"
- **Bunking**: "Can I bunk a class?", "How do I reach 75%?"
- **Marks and GPA**: "Show my marks", "What is my CGPA?", "Weakest subject"
- **Exams**: "Upcoming exams", "Am I eligible for exams?"
- **Leave**: "My leave status"
- **Profile**: "Show my profile\""""


def handle_attendance_overall(db: Session, student: Student) -> str:
    records = db.query(Attendance).filter(Attendance.student_id == student.id).all()
    if not records:
        return "No classes have been marked for you yet."

    total = len(records)
    present = sum(1 for r in records if r.status == "P")
    absent = sum(1 for r in records if r.status == "A")
    pct = _percent(present, total)

    if pct >= 85:
        verdict = "You are comfortably above the 75% line."
    elif pct >= TARGET:
        verdict = "You are above the 75% line, but not by much."
    else:
        verdict = "You are below the 75% line."

    return f"""**Overall attendance**

| Measure | Classes |
|---------|---------|
| Held | {total} |
| Present | {present} |
| Absent | {absent} |
| Duty leave | {total - present - absent} |
| **Percentage** | **{pct}%** |

{verdict} The line is applied to each subject separately, so check the subject-wise figures too."""


def handle_attendance_subject(db: Session, student: Student) -> str:
    rows = _by_subject(db, student)
    if not rows:
        return "No classes have been marked for you yet."

    lines = ["**Attendance by subject**", "", "| Subject | Present | Held | Percentage |", "|---------|---------|------|------------|"]
    for name, present, total in rows:
        pct = _percent(present, total)
        flag = " (below 75%)" if pct < TARGET else ""
        lines.append(f"| {_cell(name)} | {present} | {total} | {pct}%{flag} |")
    return "\n".join(lines)


def handle_bunk_check(db: Session, student: Student) -> str:
    rows = _by_subject(db, student)
    if not rows:
        return "No classes have been marked for you yet, so there is nothing to work from."

    lines = ["**Classes you can miss and stay at 75%**", "", "| Subject | Now | Can miss |", "|---------|-----|----------|"]
    for name, present, total in rows:
        pct = _percent(present, total)
        allowed = _can_miss(present, total) if pct >= TARGET else "none (below 75%)"
        lines.append(f"| {_cell(name)} | {pct}% | {allowed} |")
    return "\n".join(lines)


def handle_reach_75(db: Session, student: Student) -> str:
    rows = _by_subject(db, student)
    if not rows:
        return "No classes have been marked for you yet."

    short = [row for row in rows if _percent(row[1], row[2]) < TARGET]
    if not short:
        return "Every subject is already at 75% or above."

    lines = ["**Getting back to 75%**", "", "| Subject | Now | Attend in a row |", "|---------|-----|-----------------|"]
    for name, present, total in short:
        lines.append(f"| {_cell(name)} | {_percent(present, total)}% | {_must_attend(present, total)} |")
    return "\n".join(lines)


def handle_marks(db: Session, student: Student) -> str:
    marks = _published_marks(db, student)
    if not marks:
        return "No marks have been published for you yet."

    latest = max(mark.semester for mark, _ in marks)
    lines = [
        f"**Published marks, semester {latest}**", "",
        "| Subject | Assessment | Score | Grade |", "|---------|------------|-------|-------|",
    ]
    for mark, subject in marks:
        if mark.semester != latest:
            continue
        pct = mark.marks_obtained / mark.max_marks * 100 if mark.max_marks > 0 else 0
        lines.append(
            f"| {_cell(subject.name)} | {_cell(mark.assessment_type)} | "
            f"{mark.marks_obtained:g}/{mark.max_marks:g} | {percentage_to_grade(pct)['letter']} |"
        )
    lines += ["", "Earlier semesters are on the Results page."]
    return "\n".join(lines)


def handle_cgpa(db: Session, student: Student) -> str:
    result = gpa_service.get_cgpa(db, student.id)
    if not result["semesters"]:
        return "No marks have been published yet, so there is no CGPA to show."

    lines = [f"Your CGPA is **{result['cgpa']}**.", "", "| Semester | SGPA |", "|----------|------|"]
    lines += [f"| {s['semester']} | {s['sgpa']} |" for s in result["semesters"]]
    return "\n".join(lines)


def _subject_averages(db: Session, student: Student) -> dict:
    averages = defaultdict(list)
    for mark, subject in _published_marks(db, student):
        if mark.max_marks > 0:
            averages[subject.name].append(mark.marks_obtained / mark.max_marks * 100)
    return {name: sum(values) / len(values) for name, values in averages.items()}


def handle_best_subject(db: Session, student: Student) -> str:
    averages = _subject_averages(db, student)
    if not averages:
        return "No marks have been published for you yet."
    name = max(averages, key=averages.get)
    return f"Your strongest subject so far is **{name}**, averaging **{averages[name]:.1f}%**."


def handle_weakest_subject(db: Session, student: Student) -> str:
    averages = _subject_averages(db, student)
    if not averages:
        return "No marks have been published for you yet."
    name = min(averages, key=averages.get)
    return f"Your weakest subject so far is **{name}**, averaging **{averages[name]:.1f}%**."


def handle_eligibility(db: Session, student: Student) -> str:
    rows = _by_subject(db, student)
    if not rows:
        return "No classes have been marked for you yet."

    lines = ["**Exam eligibility by attendance**", "", "| Subject | Attendance | Standing |", "|---------|------------|----------|"]
    short = 0
    for name, present, total in rows:
        pct = _percent(present, total)
        short += pct < TARGET
        lines.append(f"| {_cell(name)} | {pct}% | {'Below 75%' if pct < TARGET else 'Eligible'} |")
    if short:
        lines += ["", f"You are below the line in {short} subject(s). Speak to your faculty advisor."]
    return "\n".join(lines)


def handle_profile(student: Student) -> str:
    fields = [
        ("Name", student.full_name),
        ("Username", student.username),
        ("Department", student.department),
        ("Semester", student.semester),
        ("Section", student.section),
        ("Roll number", student.roll_number),
        ("Merit points", student.merit_points),
        ("Merit tier", student.merit_tier or "Novice"),
        ("Email", student.email),
    ]
    rows = "\n".join(f"| {label} | {_cell(value if value is not None else 'Not set')} |" for label, value in fields)
    return f"**Your profile**\n\n| Field | Value |\n|-------|-------|\n{rows}"


def handle_leave_status(db: Session, student: Student) -> str:
    leaves = (
        db.query(LeaveRequest)
        .filter(LeaveRequest.student_id == student.id)
        .order_by(LeaveRequest.from_date.desc())
        .limit(5)
        .all()
    )
    if not leaves:
        return "You have no leave requests on record."
    lines = ["**Recent leave requests**", "", "| Type | From | To | Status |", "|------|------|----|--------|"]
    for leave in leaves:
        lines.append(
            f"| {_cell(leave.leave_type)} | {_cell(leave.from_date)} | {_cell(leave.to_date)} | "
            f"{_cell(leave.status).replace('_', ' ')} |"
        )
    return "\n".join(lines)


def handle_exam_schedule(db: Session, student: Student) -> str:
    query = db.query(ExamSchedule).filter(ExamSchedule.exam_date >= date.today().isoformat())
    if student.semester:
        query = query.filter(
            (ExamSchedule.semester == student.semester) | (ExamSchedule.semester.is_(None))
        )
    exams = query.order_by(ExamSchedule.exam_date).limit(10).all()
    if not exams:
        return "No upcoming exams are scheduled."
    lines = ["**Upcoming exams**", "", "| Subject | Type | Date | Venue |", "|---------|------|------|-------|"]
    for exam in exams:
        subject = db.query(Subject).filter(Subject.id == exam.subject_id).first()
        lines.append(
            f"| {_cell(subject.name if subject else '?')} | {_cell(exam.exam_type)} | "
            f"{exam.exam_date} | {_cell(exam.venue or 'To be announced')} |"
        )
    return "\n".join(lines)


def handle_frustrated(student: Student) -> str:
    return f"""That sounds hard, {student.full_name}. It is a normal way to feel in a heavy term.

1. Take one subject at a time, starting with the nearest exam.
2. Ask a classmate or your faculty advisor to go through the part you are stuck on.
3. If it keeps building up, speak to your college counselling service.

I can show your weakest subject or how to get back to 75% attendance if that helps."""


def handle_thank(student: Student) -> str:
    return f"You're welcome, {student.full_name}. Good luck."


def handle_distressed(student: Student) -> str:
    return f"""{student.full_name}, it sounds like you are going through a very difficult time. You do not have to handle it alone.

1. **Right now**: if you might be in danger, call your local emergency number or a crisis helpline, or go to someone you trust.
2. **At college**: your counselling service or student support cell, or a faculty advisor you are comfortable with.

This assistant only reads your academic records. It cannot contact anyone for you."""


# ─── MAIN CHAT DISPATCHER ───────────────────────────────────────────────────

def process_chat(db: Session, student: Student, message: str) -> str:
    """Main entry point. Detects intent and dispatches to a handler."""
    emotion = detect_emotion(message)
    intent = detect_intent(message)

    # Distress and frustration come before any data lookup.
    if emotion == "distressed":
        return handle_distressed(student)
    if emotion == "frustrated":
        return handle_frustrated(student)

    handlers = {
        "greeting": lambda: handle_greeting(student),
        "help": lambda: handle_help(),
        "attendance_overall": lambda: handle_attendance_overall(db, student),
        "attendance_subject": lambda: handle_attendance_subject(db, student),
        "bunk_check": lambda: handle_bunk_check(db, student),
        "reach_75": lambda: handle_reach_75(db, student),
        "marks": lambda: handle_marks(db, student),
        "cgpa": lambda: handle_cgpa(db, student),
        "sgpa": lambda: handle_cgpa(db, student),
        "best_subject": lambda: handle_best_subject(db, student),
        "weakest_subject": lambda: handle_weakest_subject(db, student),
        "eligibility": lambda: handle_eligibility(db, student),
        "profile": lambda: handle_profile(student),
        "leave_status": lambda: handle_leave_status(db, student),
        "exam_schedule": lambda: handle_exam_schedule(db, student),
        "thank": lambda: handle_thank(student),
    }

    if intent in handlers:
        return handlers[intent]()

    return (
        "I didn't understand that. Ask about attendance, marks, CGPA, exams, leave, "
        "bunking or eligibility, or type **help** for examples."
    )
