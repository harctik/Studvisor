"""Sample data: safe to run twice, current, and complete enough for every screen."""
from datetime import date

import pytest
from sqlalchemy import create_engine, func, select
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from backend.app.database import Base
from backend.app.models import Attendance, Mark, MeritLog, Student, Subject
from backend.core.demo_login import DEMO_STUDENT
from backend.seed_all import seed, tier_for, wipe
from backend.services.attendance_service import attendance_service

TODAY = date(2027, 3, 17)
PASSWORDS = {"student": "sample-only", "faculty": "sample-only", "admin": "sample-only"}


@pytest.fixture(scope="module")
def db():
    engine = create_engine("sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool)
    Base.metadata.create_all(engine)
    session = sessionmaker(bind=engine, autoflush=False)()
    seed(session, today=TODAY, passwords=PASSWORDS)
    session.commit()
    yield session
    session.close()


def row_counts(session):
    return {t.name: session.scalar(select(func.count()).select_from(t)) for t in Base.metadata.sorted_tables}


def demo(session):
    return session.query(Student).filter(Student.username == DEMO_STUDENT).one()


def test_second_run_changes_nothing(db):
    before = row_counts(db)
    assert seed(db, today=TODAY, passwords=PASSWORDS) is None
    db.commit()
    assert row_counts(db) == before


def test_reset_gives_the_same_shape_and_ids(db):
    before, student_id = row_counts(db), demo(db).id
    wipe(db)
    seed(db, today=TODAY, passwords=PASSWORDS)
    db.commit()
    assert row_counts(db) == before
    assert demo(db).id == student_id


def test_every_student_table_the_screens_read_has_rows(db):
    counts = row_counts(db)
    for table in [
        "attendance", "marks", "timetable_slots", "academic_calendar", "student_fees", "payments",
        "book_issues", "placement_drives", "placement_applications", "leave_requests", "assignments",
        "exam_schedules", "syllabus_topics", "notes", "polls", "events", "announcements", "anon_posts",
        "complaints", "lost_found", "achievements", "merit_logs", "notifications",
    ]:
        assert counts[table] > 0, table


def test_one_subject_is_below_the_line(db):
    rows = attendance_service.get_subject_wise(db, demo(db).id)
    assert [r["code"] for r in rows if r["percentage"] < 75] == ["CS204"]
    assert len(rows) == 5


def test_attendance_is_recent_and_never_in_the_future(db):
    newest = db.scalar(select(func.max(Attendance.date)))
    assert "2027-03-01" < newest < TODAY.isoformat()


def test_marks_are_published_and_tiers_follow_points(db):
    student = demo(db)
    assert db.query(Mark).filter(Mark.student_id == student.id, Mark.published.is_(True)).count() > 10
    assert db.scalar(select(func.sum(MeritLog.points)).where(MeritLog.student_id == student.id)) == student.merit_points
    for row in db.query(Student).all():
        assert row.merit_tier == tier_for(row.merit_points)
    assert db.query(Subject).filter(Subject.semester == student.semester).count() == 5
