import json
import logging
import threading
from collections import OrderedDict
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, Literal, Optional

from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException, Request, status
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from core.database import SessionLocal, get_db
from core.security import get_current_user, limiter, verify_same_origin
from models.db_models import AgentRun, ToolCall, User
from services.account_service import has_active_consent
from services.agent_graph import (
    delete_thread_checkpoints,
    get_thread_messages,
    run_agent_turn,
)
from services.feedback_service import get_feedback_for_target
from services.safety_gate import run_safety_gate

logger = logging.getLogger(__name__)

router = APIRouter(tags=["Wellness Coach Agent"])

_MAX_RUN_RESULTS = 200
_RUN_RESULTS: "OrderedDict[int, Dict[str, Any]]" = OrderedDict()
_RUN_LOCK = threading.Lock()
_ACTIVE_USER_RUNS: Dict[int, int] = {}
_BUSY_MESSAGE = "Your last message is still finishing. Please try again in a few seconds."


def claim_user_slot(user_id: int) -> bool:
    """Takes the student's only chat slot. Returns False when a message is still being answered."""
    with _RUN_LOCK:
        if user_id in _ACTIVE_USER_RUNS:
            return False
        _ACTIVE_USER_RUNS[user_id] = 0
        return True


def release_user_slot(user_id: int) -> None:
    with _RUN_LOCK:
        _ACTIVE_USER_RUNS.pop(user_id, None)


def _is_user_busy(user_id: int) -> bool:
    with _RUN_LOCK:
        return user_id in _ACTIVE_USER_RUNS


def _store_run_result(run_id: int, result: Dict[str, Any]) -> None:
    with _RUN_LOCK:
        if run_id in _RUN_RESULTS:
            _RUN_RESULTS.move_to_end(run_id)
        _RUN_RESULTS[run_id] = result
        while len(_RUN_RESULTS) > _MAX_RUN_RESULTS:
            _RUN_RESULTS.popitem(last=False)


def _get_run_result(run_id: int) -> Optional[Dict[str, Any]]:
    with _RUN_LOCK:
        return _RUN_RESULTS.get(run_id)


class AgentChatRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=2000)
    habit_overrides: Optional[Dict[str, Any]] = None
    confirm_predict: bool = False
    option_id: Optional[Literal["A", "B", "C"]] = None


# Button presses use these fixed words. The student's free text never reaches this path unchecked.
_CONFIRM_TEXT = "These details are right. Please estimate my day."
_OPTION_TEXT = {"A": "I'll take the first one.", "B": "I'll take the second one.", "C": "I'll take the third one."}


def _execute_run_in_background(
    *,
    user_id: int,
    thread_id: str,
    run_id: int,
    message: str,
    habit_overrides: Optional[Dict[str, Any]],
    confirm_predict: bool,
    option_id: Optional[str] = None,
) -> None:
    try:
        with SessionLocal() as db:
            try:
                run_agent_turn(
                    db,
                    user_id=user_id,
                    thread_id=thread_id,
                    run_id=run_id,
                    user_message=message,
                    habit_overrides=habit_overrides,
                    confirm_predict=confirm_predict,
                    option_id=option_id,
                    on_result_ready=lambda res: _store_run_result(run_id, res),
                )
            except Exception:
                logger.exception("Coach background run %s failed", run_id)
                _store_run_result(
                    run_id,
                    {
                        "reply": "The coach could not finish this request right now. You can still use the estimate on the My day page.",
                        "prediction": None,
                        "sources": [],
                        "cited_source_ids": [],
                        "ai_unavailable": True,
                    },
                )
                run_row = db.query(AgentRun).filter(AgentRun.id == run_id).first()
                if run_row is not None and run_row.status not in ("cancelled", "completed"):
                    run_row.status = "failed"  # type: ignore[assignment]
                    run_row.ended_at = datetime.now(timezone.utc)  # type: ignore[assignment]
                    db.commit()
    finally:
        with _RUN_LOCK:
            if _ACTIVE_USER_RUNS.get(user_id) == run_id:
                _ACTIVE_USER_RUNS.pop(user_id, None)


@router.post("/api/agent/chat")
@limiter.limit("10/minute")
def chat_with_agent(
    request: Request,
    payload: AgentChatRequest,
    background_tasks: BackgroundTasks,
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
    _: None = Depends(verify_same_origin),
):
    user_id = int(user.id)  # type: ignore[arg-type]
    if not has_active_consent(db, user_id, "ai_processing"):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Active AI processing consent is required before using Coach.",
        )

    # 1. Safety gate runs BEFORE any checkpoint, run row, or LLM agent call
    #    A button press carries no free text: its words are replaced by fixed ones, so there is nothing to check
    if payload.confirm_predict:
        message = _CONFIRM_TEXT
    elif payload.option_id:
        message = _OPTION_TEXT[payload.option_id]
    else:
        message = payload.message
    is_button = payload.confirm_predict or payload.option_id is not None
    safety = None if is_button else run_safety_gate(message)
    if safety is not None and safety.verdict in ("risk", "unsure", "unchecked"):
        return {
            "run_id": None,
            "status": "safety_stopped",
            "safety_verdict": safety.verdict,
            "reply": safety.support_message,
            "sources": [],
            "cited_source_ids": [],
        }

    # 2. Enforce 1 active run per student (including cancelled runs still finishing in background)
    active_run = (
        db.query(AgentRun)
        .filter(AgentRun.user_id == user_id, AgentRun.status.in_(["pending", "running"]))
        .first()
    )
    if active_run is not None or _is_user_busy(user_id):
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=_BUSY_MESSAGE)

    # 3. Enforce daily cap: 50 messages a day per student
    day_ago = datetime.now(timezone.utc) - timedelta(days=1)
    daily_count = (
        db.query(AgentRun)
        .filter(AgentRun.user_id == user_id, AgentRun.started_at >= day_ago)
        .count()
    )
    if daily_count >= 50:
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail="Daily coach limit (50 messages) reached. Try again tomorrow.",
        )

    # Claim the student's slot in one step, so two quick clicks cannot both start a run
    if not claim_user_slot(user_id):
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=_BUSY_MESSAGE)

    thread_id = f"user-{user_id}"
    try:
        run = AgentRun(
            user_id=user_id,
            thread_id=thread_id,
            trigger="chat",
            status="running",
        )
        db.add(run)
        db.commit()
        db.refresh(run)
        run_id = int(run.id)  # type: ignore[arg-type]
    except Exception:
        release_user_slot(user_id)
        raise
    with _RUN_LOCK:
        _ACTIVE_USER_RUNS[user_id] = run_id

    background_tasks.add_task(
        _execute_run_in_background,
        user_id=user_id,
        thread_id=thread_id,
        run_id=run_id,
        message=message,
        habit_overrides=payload.habit_overrides,
        confirm_predict=payload.confirm_predict,
        option_id=None if payload.confirm_predict else payload.option_id,
    )

    return {
        "run_id": run_id,
        "status": "running",
        "thread_id": thread_id,
    }


@router.get("/api/agent/runs/{run_id}")
def get_agent_run(
    run_id: int,
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    run = (
        db.query(AgentRun)
        .filter(AgentRun.id == run_id, AgentRun.user_id == user.id)
        .first()
    )
    if run is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Run not found.")

    calls = (
        db.query(ToolCall)
        .filter(ToolCall.run_id == run.id)
        .order_by(ToolCall.id.asc())
        .all()
    )

    final_response = None
    if run.status in ("completed", "failed", "cancelled"):
        final_response = _get_run_result(int(run.id))  # type: ignore[arg-type]
        if final_response is None and run.status == "completed":
            # Fallback after restart or cache eviction: read last assistant reply from student's own thread
            thread_msgs = get_thread_messages(str(run.thread_id))
            last_reply = next(
                (m["content"] for m in reversed(thread_msgs) if m.get("role") == "assistant"),
                "Done.",
            )
            final_response = {
                "reply": last_reply,
                "intent": run.intent,
                "prediction": None,
                "sources": [],
                "cited_source_ids": [],
                "ai_unavailable": False,
            }

    return {
        "run_id": run.id,
        "thread_id": run.thread_id,
        "status": run.status,
        "intent": run.intent,
        "steps": [
            {
                "tool": c.tool,
                "reason": c.reason,
                "status": c.status,
                "duration_ms": c.duration_ms,
                "source_ids": json.loads(str(c.source_ids)) if c.source_ids else [],
            }
            for c in calls
        ],
        "final_response": final_response,
        "feedback": get_feedback_for_target(
            db,
            user_id=int(user.id),  # type: ignore[arg-type]
            target_type="answer",
            target_id=int(run.id),  # type: ignore[arg-type]
        ),
    }


@router.post("/api/agent/runs/{run_id}/cancel")
def cancel_agent_run(
    run_id: int,
    request: Request,
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
    _: None = Depends(verify_same_origin),
):
    run = (
        db.query(AgentRun)
        .filter(AgentRun.id == run_id, AgentRun.user_id == user.id)
        .first()
    )
    if run is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Run not found.")

    if run.status in ("pending", "running"):
        run.status = "cancelled"  # type: ignore[assignment]
        run.ended_at = datetime.now(timezone.utc)  # type: ignore[assignment]
        db.commit()

    return {"run_id": run.id, "status": run.status}


@router.get("/api/agent/threads/current")
def get_current_thread(user: User = Depends(get_current_user)):
    thread_id = f"user-{user.id}"
    return {
        "thread_id": thread_id,
        "messages": get_thread_messages(thread_id),
    }


@router.delete("/api/agent/threads/current")
def clear_current_thread(
    request: Request,
    user: User = Depends(get_current_user),
    _: None = Depends(verify_same_origin),
):
    if _is_user_busy(int(user.id)):  # type: ignore[arg-type]
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=_BUSY_MESSAGE)
    thread_id = f"user-{user.id}"
    delete_thread_checkpoints(thread_id)
    return {"status": "cleared", "thread_id": thread_id}
