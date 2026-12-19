"""Helpful/not-helpful feedback on agent answers, plans, and reviews (no free text)."""

from collections import Counter
from typing import Any, Dict, Optional

from sqlalchemy.orm import Session

from core.clock import utc_now
from models.db_models import AgentRun, Feedback, Plan, WeeklyReview
from services.plan_service import NotFoundError

VALID_TARGET_TYPES = ("answer", "plan", "review")
VALID_FEEDBACK_REASONS = ("not_relevant", "hard_to_understand", "too_much", "wrong")


def feedback_to_dict(fb: Feedback) -> Dict[str, Any]:
    return {
        "id": fb.id,
        "target_type": fb.target_type,
        "target_id": fb.target_id,
        "helpful": bool(fb.helpful),
        "reason": fb.reason,
        "updated_at": fb.updated_at.isoformat() if fb.updated_at else None,
    }


def _verify_target_ownership(db: Session, *, user_id: int, target_type: str, target_id: int) -> None:
    if target_type == "answer":
        row = db.query(AgentRun).filter(AgentRun.id == target_id, AgentRun.user_id == user_id).first()
    elif target_type == "plan":
        row = db.query(Plan).filter(Plan.id == target_id, Plan.user_id == user_id).first()
    elif target_type == "review":
        row = db.query(WeeklyReview).filter(WeeklyReview.id == target_id, WeeklyReview.user_id == user_id).first()
    else:
        raise ValueError(f"Invalid target_type '{target_type}'.")

    if row is None:
        raise NotFoundError("Target not found.")


def upsert_feedback(
    db: Session,
    *,
    user_id: int,
    target_type: str,
    target_id: int,
    helpful: bool,
    reason: Optional[str] = None,
) -> Feedback:
    if target_type not in VALID_TARGET_TYPES:
        raise ValueError(f"Invalid target_type '{target_type}'.")
    if reason is not None and reason not in VALID_FEEDBACK_REASONS:
        raise ValueError(f"Invalid feedback reason '{reason}'.")

    _verify_target_ownership(db, user_id=user_id, target_type=target_type, target_id=target_id)
    now = utc_now()

    existing = (
        db.query(Feedback)
        .filter(
            Feedback.user_id == user_id,
            Feedback.target_type == target_type,
            Feedback.target_id == target_id,
        )
        .first()
    )
    if existing is not None:
        existing.helpful = bool(helpful)  # type: ignore[assignment]
        existing.reason = None if helpful else reason  # type: ignore[assignment]
        existing.updated_at = now  # type: ignore[assignment]
        db.commit()
        db.refresh(existing)
        return existing

    fb = Feedback(
        user_id=user_id,
        target_type=target_type,
        target_id=target_id,
        helpful=bool(helpful),
        reason=None if helpful else reason,
        created_at=now,
        updated_at=now,
    )
    db.add(fb)
    db.commit()
    db.refresh(fb)
    return fb


def get_feedback_for_target(
    db: Session,
    *,
    user_id: int,
    target_type: str,
    target_id: int,
) -> Optional[Dict[str, Any]]:
    fb = (
        db.query(Feedback)
        .filter(
            Feedback.user_id == user_id,
            Feedback.target_type == target_type,
            Feedback.target_id == target_id,
        )
        .first()
    )
    return feedback_to_dict(fb) if fb is not None else None


def build_feedback_report(db: Session) -> Dict[str, Any]:
    """Aggregated counts by target_type and reason with zero user IDs, emails, or text."""
    rows = db.query(Feedback).all()
    by_target: Dict[str, Dict[str, int]] = {
        t: {"total": 0, "helpful": 0, "not_helpful": 0} for t in VALID_TARGET_TYPES
    }
    reasons: Counter[str] = Counter()

    for r in rows:
        tt = str(r.target_type)
        bucket = by_target.setdefault(tt, {"total": 0, "helpful": 0, "not_helpful": 0})
        bucket["total"] += 1
        if r.helpful:
            bucket["helpful"] += 1
        else:
            bucket["not_helpful"] += 1
            if r.reason:
                reasons[str(r.reason)] += 1

    return {
        "total": len(rows),
        "by_target_type": by_target,
        "reasons": dict(reasons),
    }
