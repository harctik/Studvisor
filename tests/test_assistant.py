"""The study assistant: replies keep their Markdown, and only published marks count."""
import json
import re
import uuid

import pytest
from fastapi.testclient import TestClient

from backend.app.chatbot import process_chat
from backend.app.database import SessionLocal
from backend.app.models import Attendance, Mark, Student, Subject
from backend.core.security import create_access_token, hash_password
from backend.main import app
from backend.services.gpa_service import gpa_service

EMOJI = re.compile("[\U0001F000-\U0001FAFF\u2600-\u27BF]")


def _student_with_records(db):
    tag = uuid.uuid4().hex[:8]
    student = Student(
        username=f"assistant_{tag}", email=f"{tag}@example.edu",
        hashed_password=hash_password(uuid.uuid4().hex), full_name="Test Student",
        department="CSE", semester=5,
    )
    subject = Subject(code=f"T{tag}", name=f"Testing {tag}", credits=4, semester=5, department="CSE")
    db.add_all([student, subject])
    db.commit()
    for hour, status in enumerate(["P", "P", "A", "A"], start=1):
        db.add(Attendance(student_id=student.id, subject_id=subject.id, date="2026-01-05", hour=hour, status=status))
    db.add(Mark(student_id=student.id, subject_id=subject.id, marks_obtained=95, max_marks=100,
                assessment_type="CIA-1", semester="5", published=True))
    db.add(Mark(student_id=student.id, subject_id=subject.id, marks_obtained=1, max_marks=100,
                assessment_type="CIA-2", semester="5", published=False))
    db.commit()
    return student


@pytest.fixture
def db():
    session = SessionLocal()
    yield session
    session.close()


def test_streamed_tokens_rebuild_the_reply(db):
    client = TestClient(app)
    student = _student_with_records(db)
    headers = {"Authorization": f"Bearer {create_access_token({'sub': student.username, 'role': 'student', 'entity_id': student.id})}"}

    plain = client.post("/chat/", json={"query": "subject-wise attendance"}, headers=headers).json()["response"]
    stream = client.post("/chat/stream", json={"query": "subject-wise attendance"}, headers=headers)
    events = [json.loads(line[5:]) for line in stream.text.split("\n\n") if line.startswith("data:")]

    assert "".join(event["token"] for event in events) == plain
    assert "\n| Subject |" in plain
    assert [event["done"] for event in events].count(True) == 1


def test_unpublished_marks_stay_hidden(db):
    student = _student_with_records(db)

    assert "1/100" not in process_chat(db, student, "show my marks")
    assert "95/100" in process_chat(db, student, "show my marks")
    assert gpa_service.get_cgpa(db, student.id)["cgpa"] == 10


def test_bunk_and_recovery_numbers(db):
    student = _student_with_records(db)

    # 2 of 4 held: attending the next 4 gives 6 of 8, which is 75%.
    assert "| 50.0% | 4 |" in process_chat(db, student, "how do I reach 75")
    assert "none (below 75%)" in process_chat(db, student, "can i bunk a class")


@pytest.mark.parametrize("message", [
    "hello", "help", "my attendance", "show my marks", "my cgpa", "best subject",
    "weakest subject", "am i eligible", "my profile", "leave status", "exam schedule",
    "thanks", "i hate this subject", "something else entirely",
])
def test_replies_have_no_emoji(db, message):
    student = _student_with_records(db)
    assert not EMOJI.search(process_chat(db, student, message))
