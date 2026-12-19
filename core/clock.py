"""Controllable clock and student-timezone date helpers."""

from datetime import date, datetime, time, timezone
from typing import Callable, Optional
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from sqlalchemy.orm import Session

from models.db_models import User

_clock_override: Optional[Callable[[], datetime]] = None


def set_clock(fn: Optional[Callable[[], datetime]]) -> None:
    """Overrides the current UTC clock (intended for deterministic tests)."""
    global _clock_override
    _clock_override = fn


def utc_now() -> datetime:
    """Returns the current UTC datetime, respecting any test clock override."""
    if _clock_override is not None:
        dt = _clock_override()
        return dt.replace(tzinfo=timezone.utc) if dt.tzinfo is None else dt.astimezone(timezone.utc)
    return datetime.now(timezone.utc)


def resolve_zone(timezone_str: Optional[str]) -> ZoneInfo | timezone:
    if not timezone_str:
        return timezone.utc
    try:
        return ZoneInfo(str(timezone_str))
    except (ZoneInfoNotFoundError, ValueError):
        return timezone.utc


def student_now(timezone_str: Optional[str]) -> datetime:
    return utc_now().astimezone(resolve_zone(timezone_str))


def student_today(timezone_str: Optional[str]) -> date:
    return student_now(timezone_str).date()


def student_timezone_for_user(db: Session, user_id: int) -> str:
    user = db.get(User, user_id)
    return str(user.timezone) if user is not None and user.timezone else "UTC"


def student_today_for_user(db: Session, user_id: int) -> date:
    return student_today(student_timezone_for_user(db, user_id))


def local_dt_to_utc(local_date: date, local_time: time, timezone_str: Optional[str]) -> datetime:
    zone = resolve_zone(timezone_str)
    local_dt = datetime.combine(local_date, local_time).replace(tzinfo=zone)
    return local_dt.astimezone(timezone.utc)
