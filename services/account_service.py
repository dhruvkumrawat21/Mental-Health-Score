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
    EmailLog,
    EmailPreference,
    Feedback,
    Plan,
    PlanTask,
    StudentMemory,
    StudyEvent,
    User,
    WeeklyReview,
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
    email_pref = db.query(EmailPreference).filter(EmailPreference.user_id == user.id).first()
    reviews = (
        db.query(WeeklyReview)
        .filter(WeeklyReview.user_id == user.id)
        .order_by(WeeklyReview.created_at.desc())
        .all()
    )
    email_logs = (
        db.query(EmailLog)
        .filter(EmailLog.user_id == user.id)
        .order_by(EmailLog.created_at.desc())
        .all()
    )
    exams = (
        db.query(StudyEvent)
        .filter(StudyEvent.user_id == user.id)
        .order_by(StudyEvent.start_date.asc())
        .all()
    )
    memories = (
        db.query(StudentMemory)
        .filter(StudentMemory.user_id == user.id)
        .order_by(StudentMemory.created_at.asc())
        .all()
    )
    feedback_rows = (
        db.query(Feedback)
        .filter(Feedback.user_id == user.id)
        .order_by(Feedback.created_at.asc())
        .all()
    )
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
        "email_preferences": (
            {
                "enabled": bool(email_pref.enabled),
                "preferred_time": str(email_pref.preferred_time),
                "quiet_start": str(email_pref.quiet_start),
                "quiet_end": str(email_pref.quiet_end),
                "paused_until": email_pref.paused_until.isoformat() if email_pref.paused_until else None,
            }
            if email_pref is not None
            else None
        ),
        "weekly_reviews": [
            {
                "id": rv.id,
                "plan_id": rv.plan_id,
                "review_date": rv.review_date.isoformat() if rv.review_date else None,
                "numbers": json.loads(str(rv.numbers_json or "{}")),
                "finding": rv.finding,
                "obstacle_answer": rv.obstacle_answer,
                "proposed_plan_id": rv.proposed_plan_id,
                "proposal_type": rv.proposal_type,
                "reason": rv.reason,
                "explanation": rv.explanation,
                "status": rv.status,
            }
            for rv in reviews
        ],
        "email_history": [
            {
                "id": el.id,
                "kind": el.kind,
                "status": el.status,
                "provider": el.provider,
                "sent_date": el.sent_date.isoformat() if el.sent_date else None,
                "error_code": el.error_code,
                "created_at": el.created_at.isoformat() if el.created_at else None,
            }
            for el in email_logs
        ],
        "exams": [
            {
                "id": ex.id,
                "title": ex.title,
                "start_date": ex.start_date.isoformat() if ex.start_date else None,
                "end_date": ex.end_date.isoformat() if ex.end_date else None,
                "lighter_status": ex.lighter_status,
                "restore_offered": bool(ex.restore_offered),
            }
            for ex in exams
        ],
        "memories": [
            {
                "id": m.id,
                "kind": m.kind,
                "fact": m.fact,
                "confirmed_at": m.confirmed_at.isoformat() if m.confirmed_at else None,
            }
            for m in memories
        ],
        "feedback": [
            {
                "id": fb.id,
                "target_type": fb.target_type,
                "target_id": fb.target_id,
                "helpful": bool(fb.helpful),
                "reason": fb.reason,
            }
            for fb in feedback_rows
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
