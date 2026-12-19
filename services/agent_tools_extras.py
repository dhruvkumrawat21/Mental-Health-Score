"""Phase 6 coach tools: read_exams, suggest_exam, and suggest_memory (never write to DB)."""

from datetime import date
from typing import Any, Dict, List, Literal

from langchain_core.tools import StructuredTool
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from core.clock import student_today_for_user
from services.agent_tools_read import _tool_result
from services.exam_service import MAX_EXAM_DAYS, MAX_EXAM_TITLE_LEN, exam_to_dict, list_exams
from services.memory_service import MAX_MEMORY_FACT_LEN, validate_memory_text
from services.safety_gate import run_safety_gate


class _ReadExamsInput(BaseModel):
    reason: str = Field(default="Read the student's upcoming exams.")


class _SuggestExamInput(BaseModel):
    title: str = Field(..., min_length=1, max_length=MAX_EXAM_TITLE_LEN, description="Short exam title, e.g. 'Semester exams'.")
    start_date: str = Field(..., description="YYYY-MM-DD start date.")
    end_date: str = Field(..., description="YYYY-MM-DD end date.")
    reason: str = Field(default="Suggest an exam entry for the student to confirm with a button.")


class _SuggestMemoryInput(BaseModel):
    kind: Literal["study_limit", "place", "time", "dislike"] = Field(
        description="One of study_limit, place, time, or dislike."
    )
    fact: str = Field(
        ...,
        min_length=1,
        max_length=MAX_MEMORY_FACT_LEN,
        description="Short preference stated by the student in this message. Never health, feelings, medicines, names, contacts, or scores.",
    )
    reason: str = Field(default="Suggest saving a preference for the student to confirm with a button.")


def build_extras_tools(db: Session, user_id: int, run_id: int) -> List[StructuredTool]:
    def _read_exams(reason: str = "") -> Dict[str, Any]:
        today = student_today_for_user(db, user_id)
        exams = [exam_to_dict(e, today) for e in list_exams(db, user_id) if e.end_date >= today]
        return _tool_result(
            "success",
            data={"today": today.isoformat(), "exams": exams},
            message=f"Found {len(exams)} upcoming exams.",
        )

    def _suggest_exam(title: str, start_date: str, end_date: str, reason: str = "") -> Dict[str, Any]:
        clean_title = " ".join((title or "").split())
        if not clean_title or len(clean_title) > MAX_EXAM_TITLE_LEN:
            return _tool_result("validation_error", message="Exam title must be 1 to 80 characters.")
        try:
            sd = date.fromisoformat(start_date)
            ed = date.fromisoformat(end_date)
        except ValueError:
            return _tool_result("validation_error", message="Use YYYY-MM-DD for exam start and end dates.")

        today = student_today_for_user(db, user_id)
        if ed < sd or ed < today or (ed - sd).days > MAX_EXAM_DAYS:
            return _tool_result("validation_error", message="Exam dates must be valid, not in the past, and at most 45 days long.")

        gate = run_safety_gate(clean_title)
        if gate.verdict != "ok":
            return _tool_result("validation_error", message="Could not suggest that exam title.")

        return _tool_result(
            "success",
            data={
                "suggested_exam": {
                    "title": clean_title,
                    "start_date": sd.isoformat(),
                    "end_date": ed.isoformat(),
                }
            },
            message="Exam suggestion prepared. Ask the student to confirm with the Save button.",
        )

    def _suggest_memory(
        kind: Literal["study_limit", "place", "time", "dislike"],
        fact: str,
        reason: str = "",
    ) -> Dict[str, Any]:
        try:
            clean = validate_memory_text(kind, fact)
        except ValueError:
            return _tool_result(
                "validation_error",
                message="Only short study_limit, place, time, or dislike preferences can be suggested.",
            )
        return _tool_result(
            "success",
            data={
                "suggested_memory": {
                    "kind": kind,
                    "fact": clean,
                    "source_run_id": run_id,
                }
            },
            message="Memory suggestion prepared. Ask the student to confirm with the Save button.",
        )

    return [
        StructuredTool.from_function(
            func=_read_exams,
            name="read_exams",
            description="Read the student's upcoming exam dates.",
            args_schema=_ReadExamsInput,
        ),
        StructuredTool.from_function(
            func=_suggest_exam,
            name="suggest_exam",
            description="Suggest adding an exam date range when the student mentions exam dates. Never saves without a button press.",
            args_schema=_SuggestExamInput,
        ),
        StructuredTool.from_function(
            func=_suggest_memory,
            name="suggest_memory",
            description=(
                "Suggest saving a student preference (study_limit, place, time, or dislike) from what they said. "
                "Never saves without a button press, and never stores health, feelings, medicines, names, contacts, or scores."
            ),
            args_schema=_SuggestMemoryInput,
        ),
    ]
