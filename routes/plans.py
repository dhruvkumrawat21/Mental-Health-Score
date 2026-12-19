"""Goal planner and plan decisions. All of it works without Gemini."""

import logging
from typing import Any, Dict, List, Literal, Optional

from fastapi import APIRouter, Depends, HTTPException, Request, status
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from core.database import get_db
from core.security import get_current_user, limiter, verify_same_origin
from models.db_models import Plan, User
from routes.agent import claim_user_slot, release_user_slot
from services.account_service import has_active_consent
from services.agent_graph import resume_waiting_plan
from services.approval_service import StalePlanVersionError
from services.goal_planner import PlannerError, describe_result, find_goal_options, latest_saved_day
from services.plan_drafting import apply_decision, check_decision, decision_message, plan_to_dict, save_draft
from services.plan_service import NotFoundError, get_plan_for_user, list_user_plans, pause_or_resume_plan

logger = logging.getLogger(__name__)
router = APIRouter(tags=["Goals & Plans"])

Habit = Literal["sleep_hours_per_night", "avg_daily_usage_hours", "daily_unlocks", "physical_activity_hours"]


class GoalRequest(BaseModel):
    target_score: float = Field(..., ge=1, le=10)
    locked_habits: List[Habit] = Field(default_factory=list, max_length=4)


class DraftRequest(GoalRequest):
    option_id: Literal["A", "B", "C"]


class TaskEdit(BaseModel):
    habit: Habit
    target: Optional[float] = Field(default=None, ge=0, le=500)
    preferred_time: Optional[str] = Field(default=None, max_length=5)


class PlanDecision(BaseModel):
    plan_version: int = Field(..., ge=1)


class PlanEdit(PlanDecision):
    tasks: List[TaskEdit] = Field(..., min_length=1, max_length=4)


class PauseRequest(BaseModel):
    pause: bool


def _user_id(user: User) -> int:
    return int(user.id)  # type: ignore[arg-type]


def _search(db: Session, user_id: int, payload: GoalRequest) -> Dict[str, Any]:
    if not has_active_consent(db, user_id, "ai_processing"):
        raise HTTPException(status.HTTP_403_FORBIDDEN, "Allow AI processing first, in your settings.")
    base = latest_saved_day(db, user_id)
    if base is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Save an estimate of your day first.")
    try:
        result = find_goal_options(base, payload.target_score, locked_habits=payload.locked_habits)
    except PlannerError as exc:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, str(exc)) from exc
    return {**result, "message": describe_result(result)}


@router.post("/api/goals/options")
@limiter.limit("30/minute")
def goal_options(
    request: Request,
    payload: GoalRequest,
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
    _: None = Depends(verify_same_origin),
):
    return _search(db, _user_id(user), payload)


@router.post("/api/plans/draft")
@limiter.limit("20/minute")
def draft_from_option(
    request: Request,
    payload: DraftRequest,
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
    _: None = Depends(verify_same_origin),
):
    """Repeats the search on the server, so the browser cannot send its own numbers."""
    result = _search(db, _user_id(user), payload)
    option = next((o for o in result["options"] if o["option_id"] == payload.option_id), None)
    if option is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "That option is no longer available. Search again.")
    plan, _tasks = save_draft(db, user_id=_user_id(user), result=result, option=option)
    return plan_to_dict(db, plan)


@router.get("/api/plans/active")
def current_plans(user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    """The running (or paused) plan and the one waiting for approval, when there are any."""
    plans = list_user_plans(db, _user_id(user))

    def newest(*states: str) -> Optional[Dict[str, Any]]:
        plan = next((p for p in plans if p.status in states), None)
        return plan_to_dict(db, plan) if plan is not None else None

    return {"active": newest("active") or newest("paused"), "waiting": newest("pending_approval")}


@router.get("/api/plans")
def plan_history(user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    return {"plans": [plan_to_dict(db, p) for p in list_user_plans(db, _user_id(user))]}


def _decide(
    db: Session, user: User, plan_id: int, version: int, decision: str, edits: Optional[List[Dict[str, Any]]] = None
) -> Dict[str, Any]:
    user_id = _user_id(user)
    try:
        plan: Plan = check_decision(
            db, user_id=user_id, plan_id=plan_id, plan_version=version, decision=decision, edits=edits
        )
        # Continue the paused chat when it is waiting for this plan, so it knows what was decided
        if plan.status == "pending_approval" and claim_user_slot(user_id):
            try:
                resume_waiting_plan(
                    db,
                    user_id=user_id,
                    thread_id=f"user-{user_id}",
                    plan_id=plan_id,
                    decision=decision,
                    edits=edits,
                )
            except Exception as exc:
                # The decision below still counts. It is repeat-safe, so nothing is applied twice.
                logger.warning("Chat could not be resumed for plan %s: %s", plan_id, type(exc).__name__)
                db.rollback()
            finally:
                release_user_slot(user_id)
        decided = apply_decision(
            db, user_id=user_id, plan_id=plan_id, plan_version=version, decision=decision, edits=edits
        )
    except NotFoundError as exc:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Plan not found.") from exc
    except StalePlanVersionError as exc:
        raise HTTPException(status.HTTP_409_CONFLICT, "This plan has changed. Refresh to see the latest one.") from exc
    except PlannerError as exc:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status.HTTP_409_CONFLICT, "You already decided on this plan.") from exc
    return {"plan": plan_to_dict(db, decided), "message": decision_message(decided)}


@router.post("/api/plans/{plan_id}/approve")
def approve_plan(
    plan_id: int,
    payload: PlanDecision,
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
    _: None = Depends(verify_same_origin),
):
    return _decide(db, user, plan_id, payload.plan_version, "approved")


@router.post("/api/plans/{plan_id}/edit")
def edit_and_approve_plan(
    plan_id: int,
    payload: PlanEdit,
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
    _: None = Depends(verify_same_origin),
):
    """Starts the plan with the student's own smaller steps, times or removed tasks."""
    return _decide(db, user, plan_id, payload.plan_version, "edited", [t.model_dump() for t in payload.tasks])


@router.post("/api/plans/{plan_id}/reject")
def reject_plan(
    plan_id: int,
    payload: PlanDecision,
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
    _: None = Depends(verify_same_origin),
):
    return _decide(db, user, plan_id, payload.plan_version, "rejected")


@router.post("/api/plans/{plan_id}/pause")
def pause_plan(
    plan_id: int,
    payload: PauseRequest,
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
    _: None = Depends(verify_same_origin),
):
    try:
        get_plan_for_user(db, _user_id(user), plan_id)
        return plan_to_dict(db, pause_or_resume_plan(db, _user_id(user), plan_id, payload.pause))
    except NotFoundError as exc:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Plan not found.") from exc
    except ValueError as exc:
        raise HTTPException(status.HTTP_409_CONFLICT, str(exc)) from exc
