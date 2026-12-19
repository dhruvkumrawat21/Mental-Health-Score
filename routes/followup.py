"""Phase 5 endpoints: check-ins, today view, progress summary, weekly reviews, and cron runner."""

import json
import secrets
from datetime import date as DateType, timedelta
from typing import Any, Dict, List, Literal, Optional

from fastapi import APIRouter, Depends, Header, HTTPException, Request, status
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from core.clock import student_timezone_for_user, student_today_for_user
from core.config import CRON_SECRET
from core.database import get_db
from core.planner_config import PLAN_LENGTH_DAYS
from core.security import get_current_user, limiter, verify_same_origin
from models.db_models import AssessmentRecord, Checkin, Plan, PlanTask, ScheduledJob, User, WeeklyReview
from services.adherence_service import get_paused_dates, get_progress_blocks
from services.checkin_service import MAX_NOTE_LENGTH, record_checkin_with_safety
from services.exam_service import exam_to_dict, get_active_or_next_exam, process_exam_transitions
from services.feedback_service import get_feedback_for_target
from services.goal_planner import PlannerError
from services.job_service import run_due_jobs, schedule_weekly_review_job
from services.plan_drafting import plan_to_dict
from services.plan_service import NotFoundError, list_user_plans
from services.review_service import (
    ReviewLimitError,
    answer_review_question,
    ensure_missed_days_question,
    review_to_dict,
    run_weekly_review,
)

router = APIRouter(tags=["Check-ins, Progress & Reviews"])

CheckinStatus = Literal["done", "partly", "missed"]
ObstacleChoice = Literal["no_time", "forgot", "too_hard", "place_or_people", "not_motivated", "unwell"]


class CheckinRequest(BaseModel):
    date: Optional[DateType] = None
    status: CheckinStatus
    obstacle: Optional[ObstacleChoice] = None
    note: Optional[str] = Field(default=None, max_length=MAX_NOTE_LENGTH)


class ReviewAnswerRequest(BaseModel):
    obstacle: ObstacleChoice
    preferred_time: Optional[str] = Field(default=None, max_length=5)


def _user_id(user: User) -> int:
    return int(user.id)  # type: ignore[arg-type]


def _waiting_question_dict(review: Optional[WeeklyReview]) -> Optional[Dict[str, Any]]:
    if review is None or review.status != "awaiting_answer":
        return None
    return {
        "review_id": review.id,
        "plan_id": review.plan_id,
        **json.loads(str(review.question_json or "{}")),
    }


@router.post("/api/tasks/{task_id}/checkins")
@limiter.limit("60/minute")
def create_or_update_checkin(
    request: Request,
    task_id: int,
    payload: CheckinRequest,
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
    _: None = Depends(verify_same_origin),
) -> Dict[str, Any]:
    uid = _user_id(user)
    try:
        checkin, safety = record_checkin_with_safety(
            db,
            user_id=uid,
            task_id=task_id,
            checkin_date=payload.date,
            status=payload.status,
            obstacle=payload.obstacle,
            note=payload.note,
        )
    except NotFoundError as exc:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Task not found.") from exc
    except ValueError as exc:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, str(exc)) from exc

    waiting_q: Optional[Dict[str, Any]] = None
    task = db.get(PlanTask, int(checkin.task_id))  # type: ignore[arg-type]
    if task is not None:
        if payload.status == "missed":
            rv = ensure_missed_days_question(db, user_id=uid, plan_id=int(task.plan_id))  # type: ignore[arg-type]
        else:
            rv = (
                db.query(WeeklyReview)
                .filter(
                    WeeklyReview.user_id == uid,
                    WeeklyReview.plan_id == task.plan_id,
                    WeeklyReview.status == "awaiting_answer",
                )
                .order_by(WeeklyReview.id.desc())
                .first()
            )
        waiting_q = _waiting_question_dict(rv)

    return {
        "checkin": {
            "id": checkin.id,
            "task_id": checkin.task_id,
            "date": checkin.date.isoformat() if checkin.date else None,
            "status": checkin.status,
            "obstacle": checkin.obstacle,
            "note": checkin.note,
        },
        **safety,
        "waiting_question": waiting_q,
    }


def _recent_days(db: Session, user_id: int, plan: Plan, today: DateType) -> List[Dict[str, Any]]:
    """The last 7 days of this plan with every saved answer, so a forgotten day can still be filled in."""
    if plan.start_date is None:
        return []
    first: DateType = max(plan.start_date, today - timedelta(days=6))  # type: ignore[type-var,assignment]
    paused = get_paused_dates(plan, today)
    saved = (
        db.query(Checkin)
        .join(PlanTask, PlanTask.id == Checkin.task_id)
        .filter(PlanTask.plan_id == plan.id, Checkin.user_id == user_id, Checkin.date >= first)  # type: ignore[arg-type]
        .all()
    )
    days = []
    for offset in range((today - first).days + 1):
        day = first + timedelta(days=offset)
        days.append(
            {
                "date": day.isoformat(),
                "paused": day in paused,
                "answers": {
                    str(c.task_id): {"status": c.status, "obstacle": c.obstacle, "note": c.note}
                    for c in saved
                    if c.date == day
                },
            }
        )
    return days


@router.get("/api/today")
def get_today_view(
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    uid = _user_id(user)
    today = student_today_for_user(db, uid)
    tz_str = student_timezone_for_user(db, uid)

    # Backfill a missing weekly_review job for an active plan (e.g. plans started before Phase 5)
    running = db.query(Plan).filter(Plan.user_id == uid, Plan.status == "active").first()
    if running is not None:
        has_job = (
            db.query(ScheduledJob)
            .filter(
                ScheduledJob.plan_id == running.id,
                ScheduledJob.type == "weekly_review",
                ScheduledJob.status == "pending",
            )
            .first()
        )
        if has_job is None:
            if running.end_date is None:
                anchor = running.start_date or today
                running.end_date = anchor + timedelta(days=PLAN_LENGTH_DAYS - 1)  # type: ignore[assignment]
                db.commit()
            schedule_weekly_review_job(db, user_id=uid, plan=running, commit=True)

    # Run only this student's overdue reviews (never emails, never Gemini)
    run_due_jobs(db, user_id=uid, allow_emails=False, use_gemini_wording=False)
    process_exam_transitions(db, user_id=uid)

    plans = list_user_plans(db, uid)
    active_plan: Optional[Plan] = next((p for p in plans if p.status == "active"), None)
    if active_plan is None:
        active_plan = next((p for p in plans if p.status == "paused"), None)
    waiting_plan: Optional[Plan] = next((p for p in plans if p.status == "pending_approval"), None)

    tasks_today: List[Dict[str, Any]] = []
    next_review_date: Optional[str] = None
    waiting_review: Optional[WeeklyReview] = None
    if active_plan is not None:
        next_review_date = active_plan.end_date.isoformat() if active_plan.end_date else None
        if active_plan.status == "active":
            waiting_review = ensure_missed_days_question(db, user_id=uid, plan_id=int(active_plan.id))  # type: ignore[arg-type]
        plan_tasks = (
            db.query(PlanTask)
            .filter(PlanTask.plan_id == active_plan.id, PlanTask.status == "active")
            .order_by(PlanTask.id.asc())
            .all()
        )
        today_checkins = {
            int(c.task_id): c  # type: ignore[arg-type]
            for c in db.query(Checkin).filter(Checkin.user_id == uid, Checkin.date == today).all()
        }
        for t in plan_tasks:
            ch = today_checkins.get(int(t.id))  # type: ignore[arg-type]
            tasks_today.append(
                {
                    "id": t.id,
                    "title": t.title,
                    "habit": t.habit,
                    "amount": t.amount,
                    "preferred_time": t.preferred_time,
                    "today_status": ch.status if ch is not None else None,
                    "today_obstacle": ch.obstacle if ch is not None else None,
                    "today_note": ch.note if ch is not None else None,
                }
            )

    last_review = (
        db.query(WeeklyReview)
        .filter(WeeklyReview.user_id == uid, WeeklyReview.status == "completed")
        .filter(WeeklyReview.plan_id == (active_plan.id if active_plan is not None else None))
        .order_by(WeeklyReview.id.desc())
        .first()
    )
    latest_assessment = (
        db.query(AssessmentRecord)
        .filter(AssessmentRecord.user_id == uid)
        .order_by(AssessmentRecord.created_at.desc(), AssessmentRecord.id.desc())
        .first()
    )
    active_exam = get_active_or_next_exam(db, uid, today)

    return {
        "today": today.isoformat(),
        "timezone": tz_str,
        "exam": exam_to_dict(active_exam, today) if active_exam is not None else None,
        "active_plan": plan_to_dict(db, active_plan) if active_plan is not None else None,
        "tasks": tasks_today,
        "days": _recent_days(db, uid, active_plan, today) if active_plan is not None else [],
        "next_review_date": next_review_date,
        "waiting_question": _waiting_question_dict(waiting_review),
        "latest_review": (
            {
                "id": last_review.id,
                "date": last_review.review_date.isoformat(),
                "text": last_review.explanation or last_review.reason,
                "feedback": get_feedback_for_target(
                    db, user_id=uid, target_type="review", target_id=int(last_review.id)  # type: ignore[arg-type]
                ),
            }
            if last_review is not None
            else None
        ),
        "waiting_plan": plan_to_dict(db, waiting_plan) if waiting_plan is not None else None,
        "latest_estimate": (
            {
                "id": latest_assessment.id,
                "predicted_score": latest_assessment.predicted_score,
                "risk_level": latest_assessment.risk_level,
                "created_at": latest_assessment.created_at.isoformat() if latest_assessment.created_at else None,
            }
            if latest_assessment is not None
            else None
        ),
    }


@router.get("/api/progress/summary")
def get_progress_summary(
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    uid = _user_id(user)
    today = student_today_for_user(db, uid)
    plans = [
        p
        for p in list_user_plans(db, uid)
        if p.status in ("active", "paused", "superseded", "completed") and p.start_date is not None
    ]
    weeks: List[Dict[str, Any]] = []
    for p in plans:
        for block in get_progress_blocks(db, user_id=uid, plan_id=int(p.id), as_of_date=today):  # type: ignore[arg-type]
            weeks.append({"plan_id": p.id, "version": p.version, "status": p.status, **block})

    assessments = (
        db.query(AssessmentRecord)
        .filter(AssessmentRecord.user_id == uid)
        .order_by(AssessmentRecord.created_at.asc(), AssessmentRecord.id.asc())
        .limit(50)
        .all()
    )
    return {
        "weeks": weeks,
        "estimates": [
            {
                "id": a.id,
                "created_at": a.created_at.isoformat() if a.created_at else None,
                "predicted_score": a.predicted_score,
                "risk_level": a.risk_level,
            }
            for a in assessments
        ],
        "note": "These numbers show patterns in your check-ins and estimates over time. Patterns are not causes.",
    }


@router.post("/api/plans/{plan_id}/review")
def trigger_manual_review(
    plan_id: int,
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
    _: None = Depends(verify_same_origin),
) -> Dict[str, Any]:
    uid = _user_id(user)
    try:
        review = run_weekly_review(db, user_id=uid, plan_id=plan_id, trigger="manual")
    except NotFoundError as exc:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Plan not found.") from exc
    except ReviewLimitError as exc:
        raise HTTPException(status.HTTP_429_TOO_MANY_REQUESTS, str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status.HTTP_409_CONFLICT, str(exc)) from exc
    return {
        "review": review_to_dict(review),
        "feedback": get_feedback_for_target(db, user_id=uid, target_type="review", target_id=int(review.id)),  # type: ignore[arg-type]
    }


@router.post("/api/reviews/{review_id}/answer")
def answer_waiting_review(
    review_id: int,
    payload: ReviewAnswerRequest,
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
    _: None = Depends(verify_same_origin),
) -> Dict[str, Any]:
    uid = _user_id(user)
    try:
        review = answer_review_question(
            db,
            user_id=uid,
            review_id=review_id,
            obstacle=payload.obstacle,
            preferred_time=payload.preferred_time,
        )
    except NotFoundError as exc:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Review not found.") from exc
    except PlannerError as exc:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status.HTTP_409_CONFLICT, str(exc)) from exc
    return {
        "review": review_to_dict(review),
        "feedback": get_feedback_for_target(db, user_id=uid, target_type="review", target_id=int(review.id)),  # type: ignore[arg-type]
    }


@router.post("/internal/jobs/run-due")
def run_due_jobs_endpoint(
    x_cron_secret: Optional[str] = Header(default=None, alias="X-Cron-Secret"),
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    if not CRON_SECRET or not x_cron_secret or not secrets.compare_digest(x_cron_secret, CRON_SECRET):
        raise HTTPException(status.HTTP_403_FORBIDDEN, "Invalid or missing cron secret.")
    return run_due_jobs(db)
