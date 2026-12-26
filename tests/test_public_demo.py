"""The public demo: one-click sign-in, scheduled reset, closed registration and request limits."""
from datetime import timedelta

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from backend.app.database import Base, get_db
from backend.app.models import DemoState, Student
from backend.core import public_demo
from backend.core.config import get_settings
from backend.core.ratelimit import limiter
from backend.main import app


@pytest.fixture
def make():
    engine = create_engine("sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool)
    Base.metadata.create_all(engine)
    factory = sessionmaker(bind=engine, autoflush=False)

    def sessions():
        with factory() as db:
            yield db

    app.dependency_overrides[get_db] = sessions
    yield factory
    app.dependency_overrides.pop(get_db, None)


@pytest.fixture
def demo_on(monkeypatch):
    monkeypatch.setattr(get_settings(), "PUBLIC_DEMO", True)


def test_off_unless_switched_on(make, monkeypatch):
    monkeypatch.setattr(get_settings(), "PUBLIC_DEMO", False)
    client = TestClient(app)
    assert client.get("/demo").json()["enabled"] is False
    assert client.post("/demo/login").status_code == 404


def test_first_visit_fills_the_data_and_signs_in(make, demo_on):
    client = TestClient(app)
    response = client.post("/demo/login")
    assert response.status_code == 200
    token = response.json()["access_token"]
    assert client.get("/student/me", headers={"Authorization": f"Bearer {token}"}).status_code == 200


def test_stale_data_is_rebuilt_and_fresh_data_is_left_alone(make, demo_on):
    with make() as db:
        assert public_demo.refresh_if_due(db) is True
        assert public_demo.refresh_if_due(db) is False
        state = db.get(DemoState, 1)
        state.seeded_at = public_demo.utcnow() - timedelta(hours=get_settings().DEMO_RESET_HOURS + 1)
        db.query(Student).update({Student.full_name: "Changed by a visitor"})
        db.commit()
        assert public_demo.refresh_if_due(db) is True
        assert db.query(Student).filter(Student.full_name == "Changed by a visitor").count() == 0


def test_data_it_did_not_create_is_never_erased(make, demo_on):
    with make() as db:
        db.add(Student(username="real.student", email="real@example.com", hashed_password="x", full_name="Real Student"))
        db.commit()
        assert public_demo.refresh_if_due(db) is False
        assert db.query(Student).count() == 1


def test_registration_can_be_closed(make, monkeypatch):
    monkeypatch.setattr(get_settings(), "ALLOW_REGISTRATION", False)
    body = {"username": "newcomer", "email": "newcomer@example.com", "password": "long enough", "full_name": "New Comer"}
    assert TestClient(app).post("/register", json=body).status_code == 403


def test_repeated_sign_ins_are_limited(make, monkeypatch):
    monkeypatch.setattr(get_settings(), "RATE_LIMIT_LOGIN", "3/minute")
    limiter.reset()
    client = TestClient(app)
    codes = [client.post("/login", json={"username": "nobody", "password": "wrong-one"}).status_code for _ in range(5)]
    limiter.reset()
    assert codes == [401, 401, 401, 429, 429]


def test_every_route_has_a_default_limit(make, monkeypatch):
    monkeypatch.setattr(get_settings(), "RATE_LIMIT_DEFAULT", "2/minute")
    limiter.reset()
    client = TestClient(app)
    codes = [client.get("/demo").status_code for _ in range(4)]
    limiter.reset()
    assert codes == [200, 200, 429, 429]


def test_demo_visitors_do_not_see_each_others_chat(make, demo_on):
    limiter.reset()
    client = TestClient(app)
    token = client.post("/demo/login").json()["access_token"]
    headers = {"Authorization": f"Bearer {token}"}
    assert client.post("/chat/", json={"query": "what is my attendance"}, headers=headers).status_code == 200
    assert client.get("/chat/history", headers=headers).json()["messages"] == []
    limiter.reset()


def test_chat_history_is_kept_outside_the_demo(make, monkeypatch):
    limiter.reset()
    monkeypatch.setattr(get_settings(), "PUBLIC_DEMO", False)
    with make() as db:
        db.add(Student(username="kept", email="kept@example.com", hashed_password="x", full_name="Kept"))
        db.commit()
    from backend.core.security import get_current_student
    with make() as db:
        student = db.query(Student).filter_by(username="kept").one()
        student_id = student.id
    app.dependency_overrides[get_current_student] = lambda: type("S", (), {"id": student_id})()
    try:
        client = TestClient(app)
        client.post("/chat/", json={"query": "what is my attendance"})
        assert len(client.get("/chat/history").json()["messages"]) == 1
    finally:
        app.dependency_overrides.pop(get_current_student, None)
        limiter.reset()
