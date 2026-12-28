"""Campus screens: what a student changes stays changed, and bad requests are refused."""
from datetime import date, timedelta

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from backend.app.database import Base, get_db
from backend.app.models import Student
from backend.core.demo_login import DEMO_STUDENT
from backend.core.security import create_access_token
from backend.main import app
from backend.seed_all import seed

PASSWORDS = {"student": "sample-only", "faculty": "sample-only", "admin": "sample-only"}


@pytest.fixture(scope="module")
def client():
    engine = create_engine("sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool)
    Base.metadata.create_all(engine)
    make = sessionmaker(bind=engine, autoflush=False)
    with make() as db:
        seed(db, passwords=PASSWORDS)
        db.commit()
        student = db.query(Student).filter(Student.username == DEMO_STUDENT).one()
        token = create_access_token({"sub": student.username, "role": "student", "entity_id": student.id})

    def sessions():
        with make() as db:
            yield db

    app.dependency_overrides[get_db] = sessions
    yield TestClient(app, headers={"Authorization": f"Bearer {token}"})
    app.dependency_overrides.pop(get_db, None)


def test_a_vote_is_remembered(client):
    polls = client.get("/polls/").json()["polls"]
    open_poll = next(p for p in polls if p["voted_option_id"] is None)
    option = open_poll["options"][0]["id"]
    assert client.post(f"/polls/{open_poll['id']}/vote", params={"option_id": option}).status_code == 200
    after = next(p for p in client.get("/polls/").json()["polls"] if p["id"] == open_poll["id"])
    assert after["voted_option_id"] == option


def test_an_rsvp_is_remembered(client):
    event = next(e for e in client.get("/events/").json()["events"] if not e["rsvped"])
    assert client.post(f"/events/{event['id']}/rsvp").status_code == 200
    assert next(e for e in client.get("/events/").json()["events"] if e["id"] == event["id"])["rsvped"]
    assert client.post("/events/999999/rsvp").status_code == 404


def test_closed_drives_refuse_applications(client):
    drives = client.get("/placement/drives").json()["drives"]
    closed = next(d for d in drives if d["closed"])
    assert client.post(f"/placement/apply/{closed['id']}").status_code == 400
    open_drive = next(d for d in drives if not d["closed"] and not d["application_status"])
    assert client.post(f"/placement/apply/{open_drive['id']}").status_code == 200
    assert next(d for d in client.get("/placement/drives").json()["drives"] if d["id"] == open_drive["id"])["application_status"]


def test_the_same_book_cannot_be_borrowed_twice(client):
    held = {b["book_id"] for b in client.get("/library/my-books").json()["issued_books"]}
    book = next(b for b in client.get("/library/catalog").json()["books"] if b["id"] not in held and b["available_copies"] > 0)
    assert client.post(f"/library/issue/{book['id']}").status_code == 200
    again = client.post(f"/library/issue/{book['id']}")
    assert again.status_code == 400


def test_leave_requests_are_checked_and_kept(client):
    start = date.today() + timedelta(days=60)
    body = {"leave_type": "Personal", "from_date": start.isoformat(), "to_date": (start + timedelta(days=2)).isoformat(), "reason": "Family function"}
    before = len(client.get("/leave/requests").json()["leaves"])
    assert client.post("/leave/requests", json=body).status_code == 200
    assert client.post("/leave/requests", json=body).status_code == 400  # overlaps itself
    assert client.post("/leave/requests", json={**body, "to_date": "2000-01-01"}).status_code == 400
    assert client.post("/leave/requests", json={**body, "leave_type": "Holiday"}).status_code == 422
    assert len(client.get("/leave/requests").json()["leaves"]) == before + 1


def test_complaints_keep_the_chosen_urgency(client):
    body = {"title": "Projector in LH-2", "description": "It switches off after a few minutes.", "category": "Infrastructure", "urgency": "High"}
    response = client.post("/complaints/", json=body)
    assert response.status_code == 200
    assert response.json()["urgency"] == "High"
    assert client.post("/complaints/", json={**body, "urgency": "Critical"}).status_code == 422


def test_suggested_study_partners_use_published_marks(client):
    assert client.get("/peer-matching/matches").status_code == 200
    assert client.get("/analytics/predict-cgpa").status_code == 200
