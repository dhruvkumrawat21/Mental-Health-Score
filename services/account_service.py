import json
from datetime import datetime, timezone
from typing import Any, Dict, List

from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from models.db_models import (
    AgentRun,
    Approval,
    AssessmentRecord,
    Checkin,
    Consent,
    Plan,
    PlanTask,
    User,
)
from services.auth_service import verify_password


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def get_user_consents(db: Session, user_id: int) -> List[Consent]:
    return (
        db.query(Consent)
        .filter(Consent.user_id == user_id)
        .order_by(Consent.id.asc())
        .all()
    )


def has_active_consent(db: Session, user_id: int, consent_type: str = "ai_processing") -> bool:
    consent = (
        db.query(Consent)
        .filter(
            Consent.user_id == user_id,
            Consent.type == consent_type,
            Consent.granted_at.isnot(None),
            Consent.withdrawn_at.is_(None),
        )
        .first()
    )
    return consent is not None


def get_active_consent_version(db: Session, user_id: int, consent_type: str = "ai_processing") -> str | None:
    consent = (
        db.query(Consent)
        .filter(
            Consent.user_id == user_id,
            Consent.type == consent_type,
            Consent.granted_at.isnot(None),
            Consent.withdrawn_at.is_(None),
        )
        .first()
    )
    return str(consent.version) if consent is not None else None


def update_user_consent(
    db: Session,
    *,
    user_id: int,
    consent_type: str,
    granted: bool,
    version: str = "1.0",
) -> Consent:
    now = _utc_now()
    for _attempt in range(2):
        consent = (
            db.query(Consent)
            .filter(Consent.user_id == user_id, Consent.type == consent_type)
            .order_by(Consent.id.desc())
            .first()
        )
        if consent is None:
            consent = Consent(
                user_id=user_id,
                type=consent_type,
                version=version,
                granted_at=now if granted else None,
                withdrawn_at=None if granted else now,
            )
            db.add(consent)
        else:
            consent.version = version  # type: ignore[assignment]
            if granted:
                consent.granted_at = now  # type: ignore[assignment]
                consent.withdrawn_at = None  # type: ignore[assignment]
            else:
                consent.withdrawn_at = now  # type: ignore[assignment]

        try:
            db.commit()
            db.refresh(consent)
            return consent
        except IntegrityError:
            db.rollback()

    raise RuntimeError("Failed to update consent after concurrent insert retry.")


def export_user_data(db: Session, user: User) -> Dict[str, Any]:
    consents = get_user_consents(db, int(user.id))  # type: ignore[arg-type]
    assessments = (
        db.query(AssessmentRecord)
        .filter(AssessmentRecord.user_id == user.id)
        .order_by(AssessmentRecord.created_at.desc())
        .all()
    )
    plans = (
        db.query(Plan)
        .filter(Plan.user_id == user.id)
        .order_by(Plan.version.asc())
        .all()
    )
    plan_ids = [p.id for p in plans]
    tasks = db.query(PlanTask).filter(PlanTask.plan_id.in_(plan_ids)).all() if plan_ids else []
    checkins = db.query(Checkin).filter(Checkin.user_id == user.id).all()
    approvals = db.query(Approval).filter(Approval.user_id == user.id).all()
    runs = db.query(AgentRun).filter(AgentRun.user_id == user.id).all()
    from services.agent_graph import get_thread_messages

    thread_id = f"user-{user.id}"
    try:
        chats = get_thread_messages(thread_id)
    except Exception:
        chats = []

    return {
        "user": {
            "id": user.id,
            "email": user.email,
            "timezone": user.timezone,
            "is_18_plus": user.is_18_plus,
            "created_at": user.created_at.isoformat() if user.created_at else None,
        },
        "consents": [
            {
                "type": c.type,
                "version": c.version,
                "granted_at": c.granted_at.isoformat() if c.granted_at else None,
                "withdrawn_at": c.withdrawn_at.isoformat() if c.withdrawn_at else None,
            }
            for c in consents
        ],
        "assessments": [
            {
                "id": a.id,
                "created_at": a.created_at.isoformat() if a.created_at else None,
                "predicted_score": a.predicted_score,
                "risk_level": a.risk_level,
                "model_version": a.model_version,
                "range_warnings": json.loads(str(a.range_warnings)) if a.range_warnings else [],
                "sleep_hours_per_night": a.sleep_hours_per_night,
                "avg_daily_usage_hours": a.avg_daily_usage_hours,
                "daily_unlocks": a.daily_unlocks,
                "study_hours": a.study_hours,
                "physical_activity_hours": a.physical_activity_hours,
                "stress_level": a.stress_level,
            }
            for a in assessments
        ],
        "plans": [
            {
                "id": p.id,
                "version": p.version,
                "status": p.status,
                "goal": json.loads(str(p.goal_json)),
                "reason": p.reason,
                "created_at": p.created_at.isoformat() if p.created_at else None,
            }
            for p in plans
        ],
        "tasks": [
            {
                "id": t.id,
                "plan_id": t.plan_id,
                "title": t.title,
                "habit": t.habit,
                "amount": t.amount,
                "cadence": t.cadence,
                "status": t.status,
            }
            for t in tasks
        ],
        "checkins": [
            {
                "id": ch.id,
                "task_id": ch.task_id,
                "date": ch.date.isoformat() if ch.date else None,
                "status": ch.status,
                "obstacle": ch.obstacle,
                "note": ch.note,
            }
            for ch in checkins
        ],
        "approvals": [
            {
                "id": ap.id,
                "plan_id": ap.plan_id,
                "plan_version": ap.plan_version,
                "decision": ap.decision,
                "decided_at": ap.decided_at.isoformat() if ap.decided_at else None,
            }
            for ap in approvals
        ],
        "agent_runs": [
            {
                "id": r.id,
                "thread_id": r.thread_id,
                "trigger": r.trigger,
                "intent": r.intent,
                "status": r.status,
            }
            for r in runs
        ],
        "chats": chats,
    }


def delete_user_account(db: Session, user: User, password: str) -> None:
    if not verify_password(str(user.password_hash), password):
        raise ValueError("Password confirmation failed.")

    from services.agent_graph import delete_thread_checkpoints

    thread_id = f"user-{user.id}"
    # Delete user-owned assessments explicitly (legacy user_id=NULL rows are untouched)
    db.query(AssessmentRecord).filter(AssessmentRecord.user_id == user.id).delete(
        synchronize_session=False
    )
    db.delete(user)
    db.commit()
    try:
        delete_thread_checkpoints(thread_id)
    except Exception:
        pass
