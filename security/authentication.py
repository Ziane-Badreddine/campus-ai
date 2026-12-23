"""Password hashing and user authentication using bcrypt and SQLAlchemy."""

from __future__ import annotations

import bcrypt
from sqlalchemy import select
from sqlalchemy.orm import Session

from database.connection import SessionLocal
from database.models import User


def hash_password(plain_password: str) -> str:
    """Hash a plaintext password using bcrypt with a random salt."""
    if not plain_password:
        raise ValueError("Password cannot be empty.")
    return bcrypt.hashpw(plain_password.encode("utf-8"), bcrypt.gensalt()).decode("utf-8")


def verify_password(plain_password: str, password_hash: str) -> bool:
    """Safely verify a plaintext password against a stored bcrypt hash."""
    if not plain_password or not password_hash:
        return False
    try:
        return bcrypt.checkpw(plain_password.encode("utf-8"), password_hash.encode("utf-8"))
    except ValueError:
        return False


def authenticate(email: str, password: str, session: Session | None = None) -> dict | None:
    """Authenticate a user by email and password.

    Returns the safe public user dict (without ``password_hash``) or ``None``.
    """
    normalized_email = (email or "").strip().lower()
    if not normalized_email or not password:
        return None

    def _query(db: Session) -> dict | None:
        user = db.scalar(select(User).where(User.email == normalized_email))
        if user is None or not verify_password(password, user.password_hash):
            return None
        return user.to_public_dict()

    if session is not None:
        return _query(session)
    with SessionLocal() as db:
        return _query(db)


def get_user_by_id(user_id: int, session: Session | None = None) -> dict | None:
    """Fetch a public user dict by primary key, or ``None`` if not found."""
    def _query(db: Session) -> dict | None:
        user = db.get(User, user_id)
        return user.to_public_dict() if user is not None else None

    if session is not None:
        return _query(session)
    with SessionLocal() as db:
        return _query(db)
