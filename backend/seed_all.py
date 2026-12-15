"""
Sample data for Studvisor.

    python -m backend.seed_all            # fill an empty database
    python -m backend.seed_all --reset    # delete every row first

All people, companies and events are made up. Dates are relative to the day the
script runs, so attendance, deadlines and exams stay current. Running it again on
a filled database changes nothing.

Passwords come from SEED_STUDENT_PASSWORD, SEED_FACULTY_PASSWORD and
SEED_ADMIN_PASSWORD. A missing one is generated and printed once.
"""
import argparse
import os
import random
import secrets
import sys
from datetime import date, datetime, time, timedelta, timezone

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from dotenv import load_dotenv
from sqlalchemy import insert, text
from sqlalchemy.orm import Session

from backend.app.database import Base, SessionLocal, engine
from backend.app.models import (
    AcademicCalendar,
    Achievement,
    Admin,
    Announcement,
    AnonPost,
    AnonReaction,
    Assignment,
    AssignmentSubmission,
    Attendance,
    BookIssue,
    Complaint,
    DemoState,
    Event,
    EventRSVP,
    ExamSchedule,
    Faculty,
    FeeStructure,
    LeaveRequest,
    LibraryBook,
    LostFound,
    Mark,
    MeritLog,
    Note,
    Notification,
    Payment,
    PlacementApplication,
    PlacementDrive,
    Poll,
    PollOption,
    PollVote,
    Student,
    StudentFee,
    Subject,
    SyllabusTopic,
    TimetableSlot,
)
from backend.core.demo_login import DEMO_STUDENT
from backend.core.security import hash_password
from backend.services.merit_service import TIER_THRESHOLDS

INSTITUTION = "Studvisor_college"
# Tables a reset leaves alone.
KEEP_ON_RESET = {"demo_state"}
WEEKDAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
FIXED_HOLIDAYS = {
    (1, 26): "Republic Day",
    (8, 15): "Independence Day",
    (10, 2): "Gandhi Jayanti",
    (12, 25): "Christmas Day",
}

# code, name, credits, semester, department
SUBJECTS = [
    ("MA101", "Engineering Mathematics I", 4, 1, "CSE"),
    ("PH101", "Engineering Physics", 3, 1, "CSE"),
    ("ME101", "Engineering Graphics", 3, 1, "MECH"),
    ("MA102", "Engineering Mathematics II", 4, 2, "CSE"),
    ("CH101", "Engineering Chemistry", 3, 2, "CSE"),
    ("CS101", "Data Structures", 4, 3, "CSE"),
    ("CS102", "Database Systems", 4, 3, "CSE"),
    ("EC101", "Digital Electronics", 4, 3, "ECE"),
    ("CS103", "Operating Systems", 3, 4, "CSE"),
    ("CS104", "Computer Networks", 3, 4, "CSE"),
    ("EC102", "Signals and Systems", 4, 4, "ECE"),
    ("CS201", "Machine Learning", 4, 5, "CSE"),
    ("CS202", "Web Technologies", 3, 5, "CSE"),
    ("CS203", "Software Engineering", 3, 5, "CSE"),
    ("CS204", "Theory of Computation", 4, 5, "CSE"),
    ("CS205", "Compiler Design", 3, 5, "CSE"),
    ("CS301", "Cloud Computing", 3, 6, "CSE"),
]

# name, department, designation, subjects, cabin, office hours
FACULTY = [
    ("Dr. Rajesh Kumar", "CSE", "Professor", "CS101,CS103,CS205", "Block A 204", "Mon and Wed, 15:15 to 16:30"),
    ("Dr. Priya Sharma", "CSE", "Associate Professor", "CS102,CS201", "Block A 210", "Tue and Thu, 15:15 to 16:30"),
    ("Dr. Anand Verma", "CSE", "Assistant Professor", "CS104,CS202", "Block A 118", "Fri, 13:30 to 15:10"),
    ("Dr. Meena Patel", "ECE", "HOD", "EC101,EC102", "Block C 101", "Mon, 15:15 to 16:30"),
    ("Dr. Suresh Reddy", "CSE", "HOD", "CS203,CS301", "Block A 101", "Wed, 15:15 to 16:30"),
    ("Prof. Lakshmi Iyer", "CSE", "Assistant Professor", "MA101,MA102,CS204", "Block B 015", "Thu, 15:15 to 16:30"),
    ("Prof. Deepak Singh", "CSE", "Lecturer", "PH101,CH101", "Block B 022", "Tue, 15:15 to 16:30"),
]

# The demo student comes first; the rest are classmates and juniors.
STUDENTS = [
    "Aarav Sharma", "Vivaan Patel", "Aditi Reddy", "Ananya Kumar", "Ishaan Verma",
    "Diya Gupta", "Arjun Singh", "Meera Iyer", "Rohan Nair", "Kavya Menon",
    "Siddharth Joshi", "Priya Rajan", "Arnav Mishra", "Sneha Pillai", "Vikram Desai",
    "Tanvi Hegde", "Aditya Rao", "Pooja Bhat", "Karthik Suresh", "Nisha Agarwal",
    "Rahul Krishnan", "Swati Pandey", "Dev Malhotra", "Riya Saxena", "Abhinav Thakur",
]

# Weekly periods (1 to n) for the fifth and third semester sections.
WEEK_5 = {
    "Monday": ["CS201", "CS204", "CS202", "CS203", "CS205"],
    "Tuesday": ["CS203", "CS201", "CS205", "CS204", "CS202"],
    "Wednesday": ["CS204", "CS202", "CS201", "CS205", "CS203"],
    "Thursday": ["CS202", "CS203", "CS204", "CS201"],
    "Friday": ["CS205", "CS201", "CS203", "CS202", "CS204"],
    "Saturday": ["CS201", "CS203", "CS202"],
}
WEEK_3 = {
    "Monday": ["CS101", "CS102", "EC101"],
    "Tuesday": ["CS102", "EC101", "CS101"],
    "Wednesday": ["EC101", "CS101", "CS102"],
    "Thursday": ["CS101", "CS102", "EC101"],
    "Friday": ["CS102", "EC101", "CS101"],
}

# Share of held classes the demo student attended, by subject. One is below 75%.
DEMO_ATTENDANCE = {"CS201": 0.90, "CS202": 0.86, "CS203": 0.78, "CS204": 0.68, "CS205": 0.82}

SYLLABUS = {
    "CS201": ["Regression", "Classification", "Decision trees and ensembles", "Clustering", "Neural networks"],
    "CS202": ["HTTP and the browser", "HTML and CSS layout", "JavaScript and the DOM", "Server-side APIs", "Security and deployment"],
    "CS203": ["Process models", "Requirements", "Design and architecture", "Testing", "Maintenance and versioning"],
    "CS204": ["Finite automata", "Regular languages", "Context-free grammars", "Pushdown automata", "Turing machines"],
    "CS205": ["Lexical analysis", "Parsing", "Semantic analysis", "Intermediate code", "Optimisation"],
    "CS101": ["Arrays and linked lists", "Stacks and queues", "Trees", "Graphs", "Sorting and hashing"],
}

# title, author, ISBN, category, copies, shelf
BOOKS = [
    ("Introduction to Algorithms", "Thomas Cormen", "978-0262033848", "textbook", 5, "CS-A1"),
    ("Database System Concepts", "Abraham Silberschatz", "978-0078022159", "textbook", 3, "CS-A2"),
    ("Computer Networks", "Andrew Tanenbaum", "978-0132126953", "textbook", 4, "CS-A3"),
    ("Operating System Concepts", "Abraham Silberschatz", "978-1119800361", "textbook", 3, "CS-A3"),
    ("Artificial Intelligence: A Modern Approach", "Stuart Russell and Peter Norvig", "978-0134610993", "textbook", 4, "CS-B1"),
    ("Compilers: Principles, Techniques, and Tools", "Alfred Aho", "978-0321486813", "textbook", 3, "CS-B2"),
    ("Introduction to the Theory of Computation", "Michael Sipser", "978-1133187790", "textbook", 3, "CS-B2"),
    ("Software Engineering", "Ian Sommerville", "978-0133943030", "textbook", 2, "CS-B3"),
    ("Clean Code", "Robert C. Martin", "978-0132350884", "reference", 2, "REF-1"),
    ("Design Patterns", "Gamma, Helm, Johnson and Vlissides", "978-0201633610", "reference", 2, "REF-1"),
    ("The Pragmatic Programmer", "David Thomas and Andrew Hunt", "978-0135957059", "reference", 0, "REF-2"),
]


class Calendar:
    """Date helpers relative to one day."""

    def __init__(self, today: date):
        self.today = today

    def day(self, offset: int) -> date:
        return self.today + timedelta(days=offset)

    def iso(self, offset: int) -> str:
        return self.day(offset).isoformat()

    def when(self, offset: int, hour: int = 10) -> datetime:
        return datetime.combine(self.day(offset), time(hour, 0), tzinfo=timezone.utc)

    def label(self, offset: int) -> str:
        return self.day(offset).strftime("%d %b %Y")

    def teaching(self, day: date) -> bool:
        return day.weekday() != 6 and (day.month, day.day) not in FIXED_HOLIDAYS

    def next_teaching(self, offset: int) -> int:
        while not self.teaching(self.day(offset)):
            offset += 1
        return offset


def tier_for(points: int) -> str:
    return next(tier for threshold, tier in TIER_THRESHOLDS if points >= threshold)


def _passwords(given: dict | None) -> tuple[dict, list]:
    passwords, generated = {}, []
    for role in ("student", "faculty", "admin"):
        value = (given or {}).get(role) or os.getenv(f"SEED_{role.upper()}_PASSWORD")
        if not value:
            value = secrets.token_urlsafe(12)
            generated.append(role)
        passwords[role] = value
    return passwords, generated


def _people(db: Session, rng: random.Random, today: date, passwords: dict):
    db.add(Admin(username="admin", institution_id=INSTITUTION, email="admin@example.edu",
                 hashed_password=hash_password(passwords["admin"]), full_name="System Administrator"))

    subjects = {}
    for code, name, credits, semester, department in SUBJECTS:
        subjects[code] = Subject(code=code, institution_id=INSTITUTION, name=name, credits=credits,
                                 semester=semester, department=department, is_lab=False)
        db.add(subjects[code])

    faculty_hash = hash_password(passwords["faculty"])
    teachers = {}
    for name, department, designation, codes, cabin, hours in FACULTY:
        username = name.lower().replace(" ", "_").replace(".", "")
        teacher = Faculty(username=username, institution_id=INSTITUTION, email=f"{username}@example.edu",
                          hashed_password=faculty_hash, name=name, department=department,
                          designation=designation, subjects_teaching=codes, cabin=cabin, office_hours=hours)
        db.add(teacher)
        for code in codes.split(","):
            teachers[code] = teacher

    student_hash = hash_password(passwords["student"])
    students = []
    for i, name in enumerate(STUDENTS):
        username = name.lower().replace(" ", "_")
        junior = i >= 15
        department = "ECE" if junior and i % 3 == 0 else "CSE"
        points = 265 if username == DEMO_STUDENT else rng.choice([0, 30, 60, 110, 180, 230, 310, 420, 540, 610])
        student = Student(
            username=username, institution_id=INSTITUTION, email=f"{username}@example.edu",
            hashed_password=student_hash, full_name=name, department=department,
            semester=3 if junior else 5, batch_year=today.year - (1 if junior else 2), section="A",
            roll_number=f"{(today.year - (1 if junior else 2)) % 100}{department}{101 + i}",
            merit_points=points, merit_tier=tier_for(points),
        )
        db.add(student)
        students.append(student)

    db.flush()
    return subjects, teachers, students


def _timetable(db: Session, subjects, teachers):
    for semester, week in ((5, WEEK_5), (3, WEEK_3)):
        for day, codes in week.items():
            for hour, code in enumerate(codes, start=1):
                db.add(TimetableSlot(
                    institution_id=INSTITUTION, subject_id=subjects[code].id, faculty_id=teachers[code].id,
                    day=day, hour=hour, room=f"A-{300 + semester}" if semester == 5 else "B-103",
                    section="A", semester=semester,
                ))


def _attendance(db: Session, rng: random.Random, cal: Calendar, subjects, students):
    """Past classes only, taken from the timetable."""
    rows = []
    for student in students:
        demo = student.username == DEMO_STUDENT
        week = WEEK_5 if student.semester == 5 else WEEK_3
        held = {}
        for offset in range(-70 if demo else -21, 0):
            day = cal.day(offset)
            if not cal.teaching(day):
                continue
            for hour, code in enumerate(week.get(WEEKDAYS[day.weekday()], []), start=1):
                held.setdefault(code, []).append((day.isoformat(), hour))

        for code, classes in held.items():
            rate = DEMO_ATTENDANCE[code] if demo else rng.uniform(0.62, 0.96)
            missed = set(rng.sample(range(len(classes)), len(classes) - round(rate * len(classes))))
            duty_leave = set(sorted(missed)[:2]) if demo and code == "CS202" else set()
            for i, (day, hour) in enumerate(classes):
                status = "DL" if i in duty_leave else "A" if i in missed else "P"
                rows.append({
                    "institution_id": INSTITUTION, "student_id": student.id,
                    "subject_id": subjects[code].id, "date": day, "hour": hour, "status": status,
                })
    if rows:
        db.execute(insert(Attendance), rows)


def _marks(db: Session, rng: random.Random, subjects, demo, others):
    def add(student, code, obtained, maximum, kind, semester, published=True):
        db.add(Mark(institution_id=INSTITUTION, student_id=student.id, subject_id=subjects[code].id,
                    marks_obtained=obtained, max_marks=maximum, assessment_type=kind,
                    semester=str(semester), published=published))

    earlier = {
        1: {"MA101": 82, "PH101": 74}, 2: {"MA102": 86, "CH101": 78},
        3: {"CS101": 91, "CS102": 84}, 4: {"CS103": 76, "CS104": 81},
    }
    for semester, scores in earlier.items():
        for code, score in scores.items():
            add(demo, code, score, 100, "Semester exam", semester)
    for code, cia, assignment in [("CS201", 44, 18), ("CS202", 46, 19), ("CS203", 39, 16), ("CS204", 31, 13), ("CS205", 40, 17)]:
        add(demo, code, cia, 50, "CIA-1", 5)
        add(demo, code, assignment, 20, "Assignment", 5)
    # Entered but not yet released, so students do not see them.
    add(demo, "CS201", 45, 50, "CIA-2", 5, published=False)
    add(demo, "CS202", 47, 50, "CIA-2", 5, published=False)

    for student in others:
        for code in (WEEK_5 if student.semester == 5 else WEEK_3)["Monday"]:
            add(student, code, rng.randint(22, 48), 50, "CIA-1", student.semester)


def _coursework(db: Session, cal: Calendar, subjects, teachers, demo):
    for code, names in SYLLABUS.items():
        for unit, name in enumerate(names, start=1):
            db.add(SyllabusTopic(institution_id=INSTITUTION, subject_id=subjects[code].id,
                                 unit=unit, name=name, hours=9))

    # code, title, description, due offset, out of, grade (None = not submitted), graded
    assignments = [
        ("CS201", "Linear regression report", "Fit a model on the supplied data set and explain the residuals.", -34, 20, 18, True),
        ("CS202", "Responsive page layout", "Build the given design with CSS grid and flexbox.", -20, 20, 19, True),
        ("CS203", "Requirements document", "Write the functional and non-functional requirements for your project.", -3, 20, None, False),
        ("CS204", "DFA minimisation worksheet", "Minimise the four automata and show each partition step.", 3, 20, None, False),
        ("CS205", "Lexical analyser", "Write a scanner for the subset language handed out in class.", 8, 30, None, False),
        ("CS201", "Decision tree from scratch", "Implement information gain and compare with a library model.", 15, 30, None, False),
    ]
    for code, title, description, offset, maximum, grade, graded in assignments:
        item = Assignment(institution_id=INSTITUTION, faculty_id=teachers[code].id, subject_id=subjects[code].id,
                          title=title, description=description, due_date=cal.iso(offset),
                          max_marks=maximum, locked=False)
        db.add(item)
        db.flush()
        if graded or offset == -3:
            db.add(AssignmentSubmission(
                institution_id=INSTITUTION, assignment_id=item.id, student_id=demo.id,
                status="Graded" if graded else "Submitted", grade=grade,
                submitted_at=cal.when(offset - 1),
            ))

    for index, code in enumerate(["CS201", "CS202", "CS203", "CS204", "CS205"]):
        for kind, start in (("CIA-1", -33), ("CIA-2", 9)):
            db.add(ExamSchedule(
                institution_id=INSTITUTION, subject_id=subjects[code].id, exam_type=kind,
                exam_date=cal.iso(cal.next_teaching(start + index * 2)),
                start_time="09:30", end_time="11:00", venue=f"Hall {'AB'[index % 2]}", semester=5,
            ))


def _fees(db: Session, rng: random.Random, cal: Calendar, demo, students):
    year = cal.today.year if cal.today.month >= 6 else cal.today.year - 1
    structures = []
    for name, amount, category, due in [
        ("Tuition fee", 75000, "tuition", -60), ("Laboratory fee", 5000, "lab", -60),
        ("Examination fee", 3000, "exam", 12), ("Transport fee", 15000, "transport", 20),
    ]:
        structure = FeeStructure(institution_id=INSTITUTION, name=name, amount=amount, category=category,
                                 academic_year=f"{year}-{year + 1}", due_date=cal.iso(due))
        db.add(structure)
        structures.append(structure)
    db.flush()

    for student in students:
        for structure in structures:
            if student is demo:
                paid = {"tuition": 75000, "lab": 5000, "exam": 0, "transport": 7500}[structure.category]
            else:
                paid = rng.choice([0, structure.amount, structure.amount])
            status = "Paid" if paid >= structure.amount else "Partial" if paid else "Pending"
            if status == "Pending" and structure.due_date < cal.today.isoformat():
                status = "Overdue"
            fee = StudentFee(institution_id=INSTITUTION, student_id=student.id, fee_structure_id=structure.id,
                             amount_due=structure.amount, amount_paid=paid, due_date=structure.due_date,
                             status=status)
            db.add(fee)
            if student is demo and paid:
                db.flush()
                db.add(Payment(
                    institution_id=INSTITUTION, student_fee_id=fee.id, student_id=student.id, amount=paid,
                    payment_method="Bank transfer", transaction_id=f"SAMPLE-{fee.id:04d}",
                    paid_at=cal.when(-68 if status == "Paid" else -41),
                ))


def _library(db: Session, cal: Calendar, demo):
    books = {}
    for title, author, isbn, category, copies, shelf in BOOKS:
        books[title] = LibraryBook(
            institution_id=INSTITUTION, title=title, author=author, isbn=isbn, category=category,
            department="CSE", total_copies=max(copies, 1), available_copies=copies, shelf_location=shelf,
        )
        db.add(books[title])
    db.flush()

    loans = [
        ("Artificial Intelligence: A Modern Approach", -8, 6, None, "Issued"),
        ("Introduction to the Theory of Computation", -17, -3, None, "Overdue"),
        ("Clean Code", -52, -38, -40, "Returned"),
    ]
    for title, issued, due, returned, status in loans:
        book = books[title]
        db.add(BookIssue(
            institution_id=INSTITUTION, book_id=book.id, student_id=demo.id, issue_date=cal.iso(issued),
            due_date=cal.iso(due), return_date=cal.iso(returned) if returned else None, status=status,
        ))
        if status != "Returned":
            book.available_copies -= 1


def _placement(db: Session, cal: Calendar, demo):
    # company, role, LPA, minimum CGPA, departments, drive offset, apply-by offset, status, description
    drives = [
        ("Kestrel Analytics", "Data analyst intern", 6.5, 7.0, "CSE,ECE", 12, 6, "Open", "Six month internship with the reporting team."),
        ("Bluepeak Cloud", "Cloud support engineer", 8.0, 7.5, "CSE,ECE", 20, 11, "Open", "Aptitude test followed by a technical interview."),
        ("Harbourline Software", "Software engineer trainee", 9.5, 8.0, "CSE", 27, 18, "Open", "Coding round, then two interviews."),
        ("Tamarind Robotics", "Embedded systems intern", 5.5, 6.5, "ECE,EEE", 31, 21, "Open", "Work on motor control firmware."),
        ("Quillon Data", "Backend engineer", 12.0, 9.2, "CSE", 38, 25, "Open", "Systems design and coding rounds."),
        ("Meridian Grid", "Graduate engineer trainee", 6.0, 6.5, "CSE,ECE,MECH", -15, -23, "Closed", "Drive completed."),
    ]
    made = {}
    for company, role, package, cgpa, departments, drive, apply_by, status, description in drives:
        made[company] = PlacementDrive(
            institution_id=INSTITUTION, company_name=company, role_title=role, package_lpa=package,
            eligibility_cgpa=cgpa, eligible_departments=departments, drive_date=cal.iso(drive),
            last_date_apply=cal.iso(apply_by), status=status, description=description,
        )
        db.add(made[company])
    db.flush()
    for company, status, offset in (("Kestrel Analytics", "Applied", -2), ("Meridian Grid", "Shortlisted", -27)):
        db.add(PlacementApplication(institution_id=INSTITUTION, drive_id=made[company].id, student_id=demo.id,
                                    status=status, applied_at=cal.when(offset)))


def _campus(db: Session, rng: random.Random, cal: Calendar, subjects, demo, others):
    for leave_type, start, end, reason, status in [
        ("OD", 9, 10, "Representing the department at an inter-college coding contest", "Pending"),
        ("Medical", -26, -25, "Fever, doctor advised rest", "HOD_Approved"),
        ("Personal", -48, -48, "Family function", "Rejected"),
    ]:
        db.add(LeaveRequest(institution_id=INSTITUTION, student_id=demo.id, leave_type=leave_type,
                            from_date=cal.iso(start), to_date=cal.iso(end), reason=reason, status=status,
                            applied_on=cal.when(min(start - 3, -1))))

    for title, description, category, urgency, status, response, offset in [
        ("Projector in A-305 flickers", "The picture cuts out every few minutes.", "infrastructure", "Medium", "In Progress", "A technician has been assigned.", -6),
        ("Library closes before the last period ends", "Books cannot be returned after class.", "general", "Low", "Submitted", None, -2),
        ("Lab systems missing the compiler", "Six machines in Lab 2 do not have the toolchain.", "academic", "High", "Resolved", "Installed on all machines.", -29),
    ]:
        db.add(Complaint(institution_id=INSTITUTION, student_id=demo.id, title=title, description=description,
                         category=category, urgency=urgency, status=status, admin_response=response,
                         created_at=cal.when(offset)))

    for item, description, kind, location, status, offset in [
        ("Blue water bottle", "Steel bottle with a dent near the base.", "lost", "Lab 2", "open", -1),
        ("Scientific calculator", "Found on a bench after the second period.", "found", "Hall A", "open", -2),
        ("College ID card", "Handed to the library desk.", "found", "Library", "open", -4),
        ("Black umbrella", "Left near the canteen counter.", "lost", "Canteen", "open", -9),
        ("Wired earphones", "Returned to the owner.", "found", "A-305", "claimed", -13),
    ]:
        db.add(LostFound(institution_id=INSTITUTION, student_id=rng.choice(others).id, item_name=item,
                         description=description, type=kind, location=location, status=status,
                         created_at=cal.when(offset)))

    for code, title, helpful, offset in [
        ("CS204", "Pumping lemma, worked examples", 14, -5), ("CS201", "Unit 2 summary: classification metrics", 11, -8),
        ("CS205", "LL(1) and LR(0) parsing tables", 9, -12), ("CS202", "Flexbox and grid cheat sheet", 17, -19),
        ("CS203", "UML diagrams for the mini project", 6, -23), ("CS204", "Regular expression to NFA, step by step", 8, -30),
    ]:
        db.add(Note(institution_id=INSTITUTION, uploaded_by=rng.choice(others).id, subject_id=subjects[code].id,
                    title=title, helpful_count=helpful, not_helpful_count=rng.randint(0, 2),
                    created_at=cal.when(offset)))


def _community(db: Session, rng: random.Random, cal: Calendar, demo, others):
    classmates = [s for s in others if s.semester == 5]
    for question, choices, demo_choice, offset in [
        ("When should the Theory of Computation revision class be held?", ["Friday after period 5", "Saturday morning", "Monday before period 1"], None, -2),
        ("What should the department workshop cover?", ["Version control", "Automated testing", "Deploying a web app"], None, -5),
        ("Should the library stay open until 8 pm during exams?", ["Yes", "No"], 0, -11),
    ]:
        poll = Poll(institution_id=INSTITUTION, question=question, category="academic",
                    target_scope="all", created_at=cal.when(offset))
        db.add(poll)
        db.flush()
        options = [PollOption(institution_id=INSTITUTION, poll_id=poll.id, option_text=c, vote_count=0) for c in choices]
        db.add_all(options)
        db.flush()
        voters = rng.sample(classmates, 11)
        if demo_choice is not None:
            voters.append(demo)
        for voter in voters:
            option = options[demo_choice] if voter is demo else rng.choice(options)
            option.vote_count += 1
            db.add(PollVote(institution_id=INSTITUTION, poll_id=poll.id, student_id=voter.id, option_id=option.id))

    for title, description, offset, venue, going in [
        ("Code review clinic", "Bring a project and have a senior read it with you.", -18, "Lab 1", False),
        ("Open source day", "Make a first contribution with help at the table.", 6, "Seminar Hall", False),
        ("Department technical symposium", "Paper presentations and project demos.", 19, "Main Auditorium", True),
        ("Inter-department cultural evening", "Music, theatre and food stalls.", 33, "Open Ground", False),
    ]:
        event = Event(institution_id=INSTITUTION, title=title, description=description,
                      event_date=cal.iso(offset), venue=venue, organizer="Student council")
        db.add(event)
        db.flush()
        if going:
            db.add(EventRSVP(institution_id=INSTITUTION, event_id=event.id, student_id=demo.id))

    for title, content, scope, offset in [
        ("CIA-2 timetable published", f"CIA-2 starts on {cal.label(cal.next_teaching(9))}. Halls are listed on the Exams page.", "all", -2),
        ("Examination fee due", f"Pay the examination fee by {cal.label(12)} to receive your hall ticket.", "all", -4),
        ("Return overdue library books", "Books past their due date must be returned before CIA-2.", "all", -6),
        ("Placement applications open", "Check each drive for its CGPA cut-off and last date to apply.", "CSE", -9),
        ("Laboratory records", "Submit signed laboratory records to your subject faculty this fortnight.", "CSE", -12),
    ]:
        db.add(Announcement(institution_id=INSTITUTION, title=title, content=content, target_scope=scope,
                            created_at=cal.when(offset)))

    for content, category, offset, reactions in [
        ("The pumping lemma finally made sense after the third example. Do not give up on it.", "academic", -1, 12),
        ("Whoever keeps the reading room quiet, thank you.", "general", -2, 9),
        ("Can we get one more water dispenser on the third floor?", "infrastructure", -3, 17),
        ("First CIA week was rough. Sleep before the next one, it helps more than another hour of notes.", "general", -6, 21),
        ("The Friday lab overruns into the bus timing. Anyone else?", "academic", -8, 7),
    ]:
        post = AnonPost(institution_id=INSTITUTION, session_hash=secrets.token_hex(8), category=category,
                        content=content, moderated=False, flagged_count=0, created_at=cal.when(offset))
        db.add(post)
        db.flush()
        for _ in range(reactions):
            db.add(AnonReaction(institution_id=INSTITUTION, post_id=post.id,
                                session_hash=secrets.token_hex(8), reaction_type="like"))


def _recognition(db: Session, cal: Calendar, demo):
    for title, body, kind, offset, read in [
        ("Attendance below 75%", "Theory of Computation is under the line. See the Attendance page.", "attendance", -1, False),
        ("Library book overdue", "Introduction to the Theory of Computation was due for return.", "library", -2, False),
        ("Assignment graded", "Responsive page layout has been marked.", "assignment", -15, True),
        ("Fee payment recorded", "Your tuition fee payment is on record.", "fees", -67, True),
    ]:
        db.add(Notification(institution_id=INSTITUTION, user_id=demo.id, user_role="student", title=title,
                            body=body, type=kind, created_at=cal.when(offset),
                            read_at=cal.when(offset + 1) if read else None))

    # Adds up to the demo student's merit points.
    for points, reason, offset in [
        (100, "Grade A+ in Database Systems", -75), (50, "Volunteered at the orientation programme", -58),
        (40, "Shared study notes", -41), (25, "Full attendance for a week", -27),
        (20, "Assignment submitted early", -21), (20, "Assignment submitted early", -35),
        (10, "Assignment submitted on time", -4),
    ]:
        db.add(MeritLog(institution_id=INSTITUTION, student_id=demo.id, points=points, reason=reason,
                        created_at=cal.when(offset)))

    for badge_id, name, xp, offset in [
        ("first_assignment", "First Submit", 20, -35), ("grade_a_plus", "Academic Star", 100, -75),
        ("early_bird", "Early Bird", 50, -21),
    ]:
        db.add(Achievement(institution_id=INSTITUTION, student_id=demo.id, badge_id=badge_id,
                           badge_name=name, xp=xp, earned_at=cal.when(offset)))


def _academic_calendar(db: Session, cal: Calendar):
    for offset in range(-120, 151):
        day = cal.day(offset)
        holiday = FIXED_HOLIDAYS.get((day.month, day.day))
        working = cal.teaching(day)
        db.add(AcademicCalendar(
            institution_id=INSTITUTION, date=day.isoformat(), day_name=WEEKDAYS[day.weekday()],
            is_working_day=1 if working else 0, holiday_name=holiday,
            working_hours=0 if not working else 3 if day.weekday() == 5 else 5,
        ))


def seed(db: Session, today: date | None = None, passwords: dict | None = None) -> dict | None:
    """Fill an empty database. Returns None, touching nothing, if it already has students.

    Flushes but does not commit, so a caller can reset and refill in one transaction.
    """
    if db.query(Student.id).first():
        return None

    passwords, generated = _passwords(passwords)
    cal = Calendar(today or date.today())
    rng = random.Random(2024)

    subjects, teachers, students = _people(db, rng, cal.today, passwords)
    demo, others = students[0], students[1:]
    _timetable(db, subjects, teachers)
    _attendance(db, rng, cal, subjects, students)
    _marks(db, rng, subjects, demo, others)
    _coursework(db, cal, subjects, teachers, demo)
    _fees(db, rng, cal, demo, students)
    _library(db, cal, demo)
    _placement(db, cal, demo)
    _campus(db, rng, cal, subjects, demo, others)
    _community(db, rng, cal, demo, others)
    _recognition(db, cal, demo)
    _academic_calendar(db, cal)
    # Lets the public demo know this data may be erased and rebuilt
    db.merge(DemoState(id=1, seeded_at=datetime.now(timezone.utc).replace(tzinfo=None)))
    db.flush()
    return {role: passwords[role] for role in generated}


def wipe(db: Session) -> None:
    """Delete every row and restart the ids, so tokens issued for sample users stay valid."""
    tables = [t for t in reversed(Base.metadata.sorted_tables) if t.name not in KEEP_ON_RESET]
    if db.get_bind().dialect.name == "postgresql":
        names = ", ".join(f'"{t.name}"' for t in tables)
        db.execute(text(f"TRUNCATE TABLE {names} RESTART IDENTITY CASCADE"))
    else:
        for table in tables:
            db.execute(table.delete())
    db.expire_all()


def main() -> None:
    load_dotenv()
    parser = argparse.ArgumentParser(description="Fill the database with sample data.")
    parser.add_argument("--reset", action="store_true", help="delete every row first")
    args = parser.parse_args()

    Base.metadata.create_all(bind=engine)
    with SessionLocal() as db:
        if args.reset:
            wipe(db)
        generated = seed(db)
        db.commit()

    if generated is None:
        print("The database already has students; nothing changed. Use --reset to start again.")
        return
    print("Sample data added.")
    print(f"  Student: {DEMO_STUDENT}   Faculty: dr_rajesh_kumar   Admin: admin")
    for role, password in generated.items():
        print(f"  Generated {role} password (shown once): {password}")


if __name__ == "__main__":
    main()
