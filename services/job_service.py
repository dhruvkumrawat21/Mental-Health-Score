"""Atomic scheduled job claiming, crash recovery, email rescheduling, and execution."""

import json
import logging
from datetime import time, timedelta
from typing import Dict, Optional
from uuid import uuid4

from sqlalchemy import and_, or_, update
from sqlalchemy.orm import Session

from core.clock import local_dt_to_utc, student_timezone_for_user, student_today_for_user, utc_now
from models.db_models import EmailLog, Plan, ScheduledJob, StudyEvent
from services.account_service import has_active_consent
from services.email_service import (
    EmailSender,
    can_send_email_now,
    get_or_create_preferences,
    next_allowed_email_utc,
    send_reminder_email,
)
from services.review_service import run_weekly_review

logger = logging.getLogger(__name__)

JOB_STALE_MINUTES = 15
MAX_JOB_ATTEMPTS = 3


def schedule_weekly_review_job(
    db: Session,
    *,
    user_id: int,
    plan: Plan,
    commit: bool = True,
) -> Optional[ScheduledJob]:
    """Schedules a weekly review job for plan.end_date at 18:00 in the student's timezone (stored in UTC)."""
    if plan.end_date is None:
        return None
    existing_pending = (
        db.query(ScheduledJob)
        .filter(
            ScheduledJob.plan_id == plan.id,
            ScheduledJob.type == "weekly_review",
            ScheduledJob.status == "pending",
        )
        .first()
    )
    if existing_pending is not None:
        return existing_pending

    tz_str = student_timezone_for_user(db, user_id)
    due_at = local_dt_to_utc(plan.end_date, time(18, 0), tz_str)  # type: ignore[arg-type]
    job = ScheduledJob(
        user_id=user_id,
        plan_id=plan.id,
        type="weekly_review",
        due_at=due_at,
        status="pending",
        idempotency_key=f"weekly-review-plan-{plan.id}-v{plan.version}-{uuid4().hex[:8]}",
        attempts=0,
        created_at=utc_now(),
    )
    db.add(job)
    if commit:
        db.commit()
        db.refresh(job)
    return job


def schedule_email_job_if_eligible(
    db: Session,
    *,
    user_id: int,
    kind: str,
    plan_id: Optional[int] = None,
    commit: bool = True,
) -> Optional[ScheduledJob]:
    """Queues an email job only when consent is active, emails are enabled, and not paused."""
    if not has_active_consent(db, user_id, "email_reminders"):
        return None
    pref = get_or_create_preferences(db, user_id)
    if not pref.enabled:
        return None
    today_local = student_today_for_user(db, user_id)
    if pref.paused_until is not None and today_local <= pref.paused_until:
        return None

    existing = (
        db.query(ScheduledJob)
        .filter(
            ScheduledJob.user_id == user_id,
            ScheduledJob.type == f"email_{kind}",
            ScheduledJob.status == "pending",
        )
        .first()
    )
    if existing is not None:
        return existing

    due_at = next_allowed_email_utc(db, user_id)
    if due_at is None:
        return None

    job = ScheduledJob(
        user_id=user_id,
        plan_id=plan_id,
        type=f"email_{kind}",
        due_at=due_at,
        status="pending",
        idempotency_key=f"email-{kind}-u{user_id}-{uuid4().hex[:10]}",
        attempts=0,
        payload_json=json.dumps({"kind": kind}),
        created_at=utc_now(),
    )
    db.add(job)
    if commit:
        db.commit()
        db.refresh(job)
    return job


def schedule_exam_check_job(
    db: Session,
    *,
    user_id: int,
    exam: StudyEvent,
    commit: bool = True,
) -> ScheduledJob:
    tz_str = student_timezone_for_user(db, user_id)
    lead_date = exam.start_date - timedelta(days=3)  # type: ignore[operator]
    due_at = local_dt_to_utc(lead_date, time(8, 0), tz_str)  # type: ignore[arg-type]
    job = ScheduledJob(
        user_id=user_id,
        type="exam_check",
        due_at=due_at,
        status="pending",
        idempotency_key=f"exam-check-{exam.id}-{uuid4().hex[:8]}",
        attempts=0,
        created_at=utc_now(),
    )
    db.add(job)
    if commit:
        db.commit()
        db.refresh(job)
    return job


def cancel_plan_jobs(db: Session, plan_id: int, *, commit: bool = False) -> int:
    count = (
        db.query(ScheduledJob)
        .filter(ScheduledJob.plan_id == plan_id, ScheduledJob.status == "pending")
        .update({ScheduledJob.status: "cancelled"}, synchronize_session=False)
    )
    if commit:
        db.commit()
    return int(count)


def _claim_job(db: Session, job_id: int) -> Optional[ScheduledJob]:
    now = utc_now().replace(tzinfo=None)
    stale_cutoff = now - timedelta(minutes=JOB_STALE_MINUTES)
    stmt = (
        update(ScheduledJob)
        .where(
            ScheduledJob.id == job_id,
            or_(
                and_(ScheduledJob.status == "pending", ScheduledJob.due_at <= now),  # type: ignore[arg-type]
                and_(
                    ScheduledJob.status == "running",
                    ScheduledJob.claimed_at.isnot(None),
                    ScheduledJob.claimed_at <= stale_cutoff,  # type: ignore[arg-type]
                    ScheduledJob.attempts < MAX_JOB_ATTEMPTS,  # type: ignore[arg-type]
                ),
            ),
        )
        .values(
            status="running",
            claimed_at=now,
            attempts=ScheduledJob.attempts + 1,
        )
        .execution_options(synchronize_session=False)
    )
    res = db.execute(stmt)
    db.commit()
    if getattr(res, "rowcount", 0) != 1:
        return None
    db.expire_all()
    return db.get(ScheduledJob, job_id)


def run_due_jobs(
    db: Session,
    *,
    user_id: Optional[int] = None,
    email_sender: Optional[EmailSender] = None,
    allow_emails: bool = True,
    use_gemini_wording: bool = True,
) -> Dict[str, int]:
    """
    Atomically claims and executes due jobs (and recovers stale crashed jobs up to 3 attempts).
    Works identically on SQLite and Postgres.
    """
    now = utc_now().replace(tzinfo=None)
    stale_cutoff = now - timedelta(minutes=JOB_STALE_MINUTES)

    exhausted_q = db.query(ScheduledJob).filter(
        ScheduledJob.status == "running",
        ScheduledJob.claimed_at.isnot(None),
        ScheduledJob.claimed_at <= stale_cutoff,  # type: ignore[arg-type]
        ScheduledJob.attempts >= MAX_JOB_ATTEMPTS,  # type: ignore[arg-type]
    )
    if user_id is not None:
        exhausted_q = exhausted_q.filter(ScheduledJob.user_id == user_id)
    if not allow_emails:
        exhausted_q = exhausted_q.filter(ScheduledJob.type == "weekly_review")
    exhausted_count = exhausted_q.update(
        {ScheduledJob.status: "failed", ScheduledJob.last_error: "max_attempts_exceeded"},
        synchronize_session=False,
    )
    db.commit()  # always: even an update of zero rows holds SQLite's write lock until the commit

    candidates_q = db.query(ScheduledJob.id).filter(
        or_(
            and_(ScheduledJob.status == "pending", ScheduledJob.due_at <= now),  # type: ignore[arg-type]
            and_(
                ScheduledJob.status == "running",
                ScheduledJob.claimed_at.isnot(None),
                ScheduledJob.claimed_at <= stale_cutoff,  # type: ignore[arg-type]
                ScheduledJob.attempts < MAX_JOB_ATTEMPTS,  # type: ignore[arg-type]
            ),
        )
    )
    if user_id is not None:
        candidates_q = candidates_q.filter(ScheduledJob.user_id == user_id)
    if not allow_emails:
        candidates_q = candidates_q.filter(ScheduledJob.type == "weekly_review")

    candidate_ids = [int(row[0]) for row in candidates_q.order_by(ScheduledJob.due_at.asc()).all()]
    summary = {"claimed": 0, "completed": 0, "failed": 0, "skipped": 0, "rescheduled": 0, "exhausted": int(exhausted_count)}

    for job_id in candidate_ids:
        job = _claim_job(db, job_id)
        if job is None:
            summary["skipped"] += 1
            continue
        summary["claimed"] += 1

        try:
            job_type = str(job.type)
            if job_type == "weekly_review":
                if job.plan_id is None:
                    job.status = "cancelled"  # type: ignore[assignment]
                    db.commit()
                    continue
                plan = db.get(Plan, int(job.plan_id))  # type: ignore[arg-type]
                if plan is None or plan.status != "active":
                    job.status = "cancelled"  # type: ignore[assignment]
                    db.commit()
                    continue

                uid = int(job.user_id)  # type: ignore[arg-type]
                review = run_weekly_review(
                    db,
                    user_id=uid,
                    plan_id=int(job.plan_id),  # type: ignore[arg-type]
                    trigger="scheduled",
                    job_id=int(job.id),  # type: ignore[arg-type]
                    use_gemini_wording=use_gemini_wording,
                )

                # Mark completed and, if the same plan is still active, roll end_date +7 days & schedule next review
                job.status = "completed"  # type: ignore[assignment]
                job.completed_at = utc_now()  # type: ignore[assignment]
                db.refresh(plan)
                if plan.status == "active":
                    today = student_today_for_user(db, uid)
                    plan.end_date = today + timedelta(days=7)  # type: ignore[assignment]
                    schedule_weekly_review_job(db, user_id=uid, plan=plan, commit=False)
                db.commit()
                summary["completed"] += 1

                email_kind = (
                    "missed_days"
                    if review.proposal_type == "ask_obstacle"
                    else ("well_done" if review.finding == "strong_progress" else "weekly_review")
                )
                schedule_email_job_if_eligible(db, user_id=uid, kind=email_kind, plan_id=int(plan.id))  # type: ignore[arg-type]

            elif job_type == "exam_check":
                from services.exam_service import process_exam_transitions

                uid = int(job.user_id)  # type: ignore[arg-type]
                process_exam_transitions(db, user_id=uid)
                job.status = "completed"  # type: ignore[assignment]
                job.completed_at = utc_now()  # type: ignore[assignment]
                db.commit()
                summary["completed"] += 1
            elif job_type.startswith("email_"):
                uid = int(job.user_id)  # type: ignore[arg-type]
                # Crash guard: if an email log already exists for this job, do not send again!
                prior_log = db.query(EmailLog).filter(EmailLog.job_id == job.id).first()
                if prior_log is not None:
                    job.status = "failed"  # type: ignore[assignment]
                    job.last_error = "already_attempted_crash_guard"  # type: ignore[assignment]
                    db.commit()
                    summary["failed"] += 1
                    continue

                allowed, reason = can_send_email_now(db, uid)
                if not allowed:
                    if reason in ("quiet_hours", "daily_limit"):
                        next_utc = next_allowed_email_utc(db, uid)
                        if next_utc is not None:
                            job.due_at = next_utc  # type: ignore[assignment]
                            job.status = "pending"  # type: ignore[assignment]
                            job.claimed_at = None  # type: ignore[assignment]
                            job.attempts = max(0, int(job.attempts) - 1)  # type: ignore[assignment]
                            db.commit()
                            summary["rescheduled"] += 1
                            continue
                    job.status = "cancelled"  # type: ignore[assignment]
                    job.last_error = reason  # type: ignore[assignment]
                    db.commit()
                    continue

                kind = job_type.removeprefix("email_")
                email_log = send_reminder_email(
                    db,
                    user_id=uid,
                    kind=kind,
                    job_id=int(job.id),  # type: ignore[arg-type]
                    sender=email_sender,
                )
                if email_log.status == "failed":
                    job.status = "failed"  # type: ignore[assignment]
                    job.last_error = email_log.error_code  # type: ignore[assignment]
                    db.commit()
                    summary["failed"] += 1
                else:
                    job.status = "completed"  # type: ignore[assignment]
                    job.completed_at = utc_now()  # type: ignore[assignment]
                    db.commit()
                    summary["completed"] += 1
            else:
                job.status = "failed"  # type: ignore[assignment]
                job.last_error = "unknown_job_type"  # type: ignore[assignment]
                db.commit()
                summary["failed"] += 1
        except Exception as exc:
            logger.warning("Scheduled job %s failed: %s", job_id, type(exc).__name__)
            db.rollback()
            refreshed = db.get(ScheduledJob, job_id)
            if refreshed is not None:
                refreshed.last_error = type(exc).__name__[:250]  # type: ignore[assignment]
                if int(refreshed.attempts) >= MAX_JOB_ATTEMPTS:
                    refreshed.status = "failed"  # type: ignore[assignment]
                    summary["failed"] += 1
                else:
                    refreshed.status = "pending"  # type: ignore[assignment]
                db.commit()

    return summary
