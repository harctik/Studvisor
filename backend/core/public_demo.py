"""Sample data for the public demo, rebuilt on a schedule.

Only a database that the seed script filled is ever erased: the script leaves a
marker row behind, and without that row existing data is left alone.
"""
import logging
import os
from datetime import datetime, timedelta, timezone

from sqlalchemy import update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from backend.app.models import DemoState, Student
from backend.core.config import get_settings

logger = logging.getLogger("Studvisor.demo")


def utcnow() -> datetime:
    return datetime.now(timezone.utc).replace(tzinfo=None)


def _passwords() -> dict:
    """Staff passwords from the environment; the seed generates the rest."""
    return {role: os.getenv(f"SEED_{role.upper()}_PASSWORD") for role in ("student", "faculty", "admin")}


def refresh_if_due(db: Session) -> bool:
    """Fill an empty database, or refill a sample one that is older than
    DEMO_RESET_HOURS. Returns True when the data was rebuilt."""
    from backend.seed_all import seed, wipe

    state = db.get(DemoState, 1)
    if state is None:
        if db.query(Student.id).first() is not None:
            return False
        try:
            seed(db, passwords=_passwords())
            db.commit()
        except IntegrityError:  # another request filled it first
            db.rollback()
            return False
        logger.info("Sample data added")
        return True

    now = utcnow()
    cutoff = now - timedelta(hours=get_settings().DEMO_RESET_HOURS)
    # Claiming the row first means only one request rebuilds the data.
    claimed = db.execute(
        update(DemoState).where(DemoState.id == 1, DemoState.seeded_at < cutoff).values(seeded_at=now)
    ).rowcount
    if not claimed:
        db.rollback()
        return False
    wipe(db)
    seed(db, passwords=_passwords())
    db.commit()
    logger.info("Sample data rebuilt")
    return True
