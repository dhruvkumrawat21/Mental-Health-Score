"""Phase 6 endpoints: exams, calendar .ics export, student memory, and feedback."""

from datetime import date
from typing import Any, Dict, Literal, Optional

from fastapi import APIRouter, Depends, HTTPException, Request, Response, status
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from core.clock import student_today_for_user
from core.database import get_db
from core.security import get_current_user, limiter, verify_same_origin
from models.db_models import User
from services.calendar_service import build_plan_ics
from services.exam_service import create_exam, delete_exam, exam_to_dict, list_exams
from services.feedback_service import feedback_to_dict, upsert_feedback
from services.job_service import schedule_exam_check_job
from services.memory_service import (
    MAX_MEMORY_FACT_LEN,
    delete_all_memories,
    delete_memory,
    list_memories,
    memory_to_dict,
    save_memory,
    update_memory,
)
from services.plan_service import NotFoundError
from services.safety_gate import SafetyStoppedError

router = APIRouter(tags=["Exams, Memory, Calendar & Feedback"])

MemoryKind = Literal["study_limit", "place", "time", "dislike"]
FeedbackTarget = Literal["answer", "plan", "review"]
FeedbackReason = Literal["not_relevant", "hard_to_understand", "too_much", "wrong"]


class ExamCreateRequest(BaseModel):
    title: str = Field(..., min_length=1, max_length=80)
    start_date: date
    end_date: date


class MemoryCreateRequest(BaseModel):
    kind: MemoryKind
    fact: str = Field(..., min_length=1, max_length=MAX_MEMORY_FACT_LEN)
    source_run_id: Optional[int] = None


class MemoryPatchRequest(BaseModel):
    kind: Optional[MemoryKind] = None
    fact: Optional[str] = Field(default=None, min_length=1, max_length=MAX_MEMORY_FACT_LEN)


class FeedbackRequest(BaseModel):
    target_type: FeedbackTarget
    target_id: int = Field(..., ge=1)
    helpful: bool
    reason: Optional[FeedbackReason] = None


def _support_answer(exc: SafetyStoppedError) -> Any:
    """Nothing was saved. "support" tells the screen to show the help card instead of an error line."""
    return JSONResponse({"detail": str(exc), "support": True}, status_code=status.HTTP_422_UNPROCESSABLE_CONTENT)


def _user_id(user: User) -> int:
    return int(user.id)  # type: ignore[arg-type]


@router.get("/api/exams")
def get_exams(
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    uid = _user_id(user)
    today = student_today_for_user(db, uid)
    return {"exams": [exam_to_dict(e, today) for e in list_exams(db, uid)]}


@router.post("/api/exams", status_code=status.HTTP_201_CREATED)
@limiter.limit("30/minute")
def post_exam(
    request: Request,
    payload: ExamCreateRequest,
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
    _: None = Depends(verify_same_origin),
) -> Any:
    uid = _user_id(user)
    try:
        exam = create_exam(
            db,
            user_id=uid,
            title=payload.title,
            start_date=payload.start_date,
            end_date=payload.end_date,
        )
    except SafetyStoppedError as exc:
        return _support_answer(exc)
    except ValueError as exc:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, str(exc)) from exc

    schedule_exam_check_job(db, user_id=uid, exam=exam)
    today = student_today_for_user(db, uid)
    return {"exam": exam_to_dict(exam, today)}


@router.delete("/api/exams/{exam_id}")
def remove_exam(
    exam_id: int,
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
    _: None = Depends(verify_same_origin),
) -> Dict[str, str]:
    try:
        delete_exam(db, _user_id(user), exam_id)
    except NotFoundError as exc:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Exam not found.") from exc
    return {"status": "deleted"}


@router.get("/api/plans/{plan_id}/calendar.ics")
def download_plan_calendar(
    plan_id: int,
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> Response:
    try:
        ics_bytes, without_time = build_plan_ics(db, user_id=_user_id(user), plan_id=plan_id)
    except NotFoundError as exc:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Plan not found.") from exc
    except ValueError as exc:
        raise HTTPException(status.HTTP_409_CONFLICT, str(exc)) from exc

    return Response(
        content=ics_bytes,
        media_type="text/calendar; charset=utf-8",
        headers={
            "Content-Disposition": f'attachment; filename="plan-{plan_id}.ics"',
            "X-Tasks-Without-Time": str(without_time),
        },
    )


@router.get("/api/me/memory")
def get_memories(
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    return {"memories": [memory_to_dict(m) for m in list_memories(db, _user_id(user))]}


@router.post("/api/me/memory", status_code=status.HTTP_201_CREATED)
@limiter.limit("30/minute")
def post_memory(
    request: Request,
    payload: MemoryCreateRequest,
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
    _: None = Depends(verify_same_origin),
) -> Any:
    try:
        mem = save_memory(
            db,
            user_id=_user_id(user),
            kind=payload.kind,
            fact=payload.fact,
            source_run_id=payload.source_run_id,
        )
    except SafetyStoppedError as exc:
        return _support_answer(exc)
    except ValueError as exc:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, str(exc)) from exc
    return {"memory": memory_to_dict(mem)}


@router.patch("/api/me/memory/{memory_id}")
def patch_memory(
    memory_id: int,
    payload: MemoryPatchRequest,
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
    _: None = Depends(verify_same_origin),
) -> Any:
    try:
        mem = update_memory(
            db,
            user_id=_user_id(user),
            memory_id=memory_id,
            kind=payload.kind,
            fact=payload.fact,
        )
    except NotFoundError as exc:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Memory not found.") from exc
    except SafetyStoppedError as exc:
        return _support_answer(exc)
    except ValueError as exc:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, str(exc)) from exc
    return {"memory": memory_to_dict(mem)}


@router.delete("/api/me/memory/{memory_id}")
def remove_memory(
    memory_id: int,
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
    _: None = Depends(verify_same_origin),
) -> Dict[str, str]:
    try:
        delete_memory(db, _user_id(user), memory_id)
    except NotFoundError as exc:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Memory not found.") from exc
    return {"status": "deleted"}


@router.delete("/api/me/memory")
def clear_memories(
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
    _: None = Depends(verify_same_origin),
) -> Dict[str, Any]:
    deleted = delete_all_memories(db, _user_id(user))
    return {"status": "cleared", "deleted": deleted}


@router.post("/api/feedback")
@limiter.limit("60/minute")
def post_feedback(
    request: Request,
    payload: FeedbackRequest,
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
    _: None = Depends(verify_same_origin),
) -> Dict[str, Any]:
    try:
        fb = upsert_feedback(
            db,
            user_id=_user_id(user),
            target_type=payload.target_type,
            target_id=payload.target_id,
            helpful=payload.helpful,
            reason=payload.reason,
        )
    except NotFoundError as exc:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Target not found.") from exc
    except ValueError as exc:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, str(exc)) from exc
    return {"feedback": feedback_to_dict(fb)}
