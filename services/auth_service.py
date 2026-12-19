import hashlib
import secrets
from datetime import datetime, timedelta, timezone
from typing import Optional, Tuple

from argon2 import PasswordHasher
from argon2.exceptions import VerifyMismatchError
from sqlalchemy.orm import Session

from core.config import DEMO_EMAIL, DEMO_MODE, DEMO_PASSWORD, SESSION_TTL_DAYS
from models.db_models import Consent, User, UserSession

_ph = PasswordHasher()


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _as_utc(dt: datetime) -> datetime:
    return dt if dt.tzinfo is not None else dt.replace(tzinfo=timezone.utc)


def hash_password(password: str) -> str:
    return _ph.hash(password)


def verify_password(password_hash: str, password: str) -> bool:
    try:
        return _ph.verify(password_hash, password)
    except VerifyMismatchError:
        return False


def hash_session_token(raw_token: str) -> str:
    return hashlib.sha256(raw_token.encode("utf-8")).hexdigest()


def register_user(
    db: Session,
    *,
    email: str,
    password: str,
    timezone_str: str = "Asia/Kolkata",
    is_18_plus: bool = False,
) -> User:
    if not is_18_plus:
        raise ValueError("You must confirm that you are 18 or older to register.")

    clean_email = email.strip().lower()
    if len(password) < 8:
        raise ValueError("Password must be at least 8 characters long.")

    existing = db.query(User).filter(User.email == clean_email).first()
    if existing is not None:
        raise ValueError("An account with this email already exists.")

    user = User(
        email=clean_email,
        password_hash=hash_password(password),
        timezone=timezone_str.strip() or "Asia/Kolkata",
        is_18_plus=True,
        is_demo=False,
    )
    db.add(user)
    db.commit()
    db.refresh(user)
    return user


def authenticate_user(db: Session, email: str, password: str) -> Optional[User]:
    clean_email = email.strip().lower()
    user = db.query(User).filter(User.email == clean_email).first()
    if user is None:
        return None
    if not verify_password(str(user.password_hash), password):
        return None
    return user


def create_user_session(db: Session, user_id: int) -> Tuple[UserSession, str]:
    raw_token = secrets.token_urlsafe(32)
    token_hash = hash_session_token(raw_token)
    expires_at = _utc_now() + timedelta(days=SESSION_TTL_DAYS)
    session = UserSession(
        user_id=user_id,
        token_hash=token_hash,
        expires_at=expires_at,
    )
    db.add(session)
    db.commit()
    db.refresh(session)
    return session, raw_token


def get_user_by_session_token(db: Session, raw_token: Optional[str]) -> Optional[User]:
    if not raw_token:
        return None
    token_hash = hash_session_token(raw_token)
    session = (
        db.query(UserSession)
        .filter(
            UserSession.token_hash == token_hash,
            UserSession.revoked_at.is_(None),
        )
        .first()
    )
    if session is None:
        return None
    if _as_utc(session.expires_at) <= _utc_now():
        return None
    return db.query(User).filter(User.id == session.user_id).first()


def revoke_session_token(db: Session, raw_token: Optional[str]) -> bool:
    if not raw_token:
        return False
    token_hash = hash_session_token(raw_token)
    session = (
        db.query(UserSession)
        .filter(
            UserSession.token_hash == token_hash,
            UserSession.revoked_at.is_(None),
        )
        .first()
    )
    if session is None:
        return False
    session.revoked_at = _utc_now()  # type: ignore[assignment]
    db.commit()
    return True


def ensure_demo_user(db: Session) -> Optional[User]:
    """Creates or updates the demo user only when DEMO_MODE=true and DEMO_PASSWORD is set."""
    if not DEMO_MODE or not DEMO_PASSWORD:
        return None

    user = db.query(User).filter(User.email == DEMO_EMAIL).first()
    if user is None:
        user = User(
            email=DEMO_EMAIL,
            password_hash=hash_password(DEMO_PASSWORD),
            timezone="Asia/Kolkata",
            is_18_plus=True,
            is_demo=True,
        )
        db.add(user)
        db.commit()
        db.refresh(user)

    consent = (
        db.query(Consent)
        .filter(Consent.user_id == user.id, Consent.type == "ai_processing")
        .first()
    )
    if consent is None:
        db.add(
            Consent(
                user_id=user.id,
                type="ai_processing",
                version="1.0",
                granted_at=_utc_now(),
            )
        )
        db.commit()
    return user
