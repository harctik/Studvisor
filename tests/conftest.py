"""Test configuration — seed test DB before running tests."""
import os
import pytest

# Force SQLite for tests
os.environ["DATABASE_URL"] = "sqlite:///./test_studvisor.db"
os.environ["SECRET_KEY"] = "test-secret-key-for-ci"
# The suite signs in far more often than a person would; limits have their own test
os.environ["RATE_LIMIT_DEFAULT"] = "10000/minute"
os.environ["RATE_LIMIT_LOGIN"] = "10000/minute"
os.environ["ALLOW_REGISTRATION"] = "true"

from backend.app.database import Base, engine


@pytest.fixture(scope="session", autouse=True)
def setup_db():
    """Create all tables before tests, drop after."""
    Base.metadata.create_all(bind=engine)
    yield
    Base.metadata.drop_all(bind=engine)
    engine.dispose()  # Windows cannot delete the SQLite file while pooled connections hold it
    if os.path.exists("test_studvisor.db"):
        os.remove("test_studvisor.db")
