"""Read-only Python service functions and typed LangChain tool wrappers for the agent."""

import json
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional

import pandas as pd
from langchain_core.tools import StructuredTool
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from models.db_models import AssessmentRecord, Checkin, Plan, PlanTask
from services.adherence_service import evaluate_adherence as calc_adherence
from services.assessment_service import TOP_COUNTRIES, model, rag_service, shap_service
from services.thresholds import check_training_range_warnings, classify_risk_level


def _tool_result(
    status: str,
    data: Any = None,
    message: str = "",
) -> Dict[str, Any]:
    return {"status": status, "data": data, "message": message}


def get_student_history(db: Session, *, user_id: int, days: int = 14) -> Dict[str, Any]:
    """Reads recent assessments, active plan, and check-ins for the logged-in student only."""
    safe_days = max(1, min(90, int(days)))
    cutoff = datetime.now(timezone.utc) - timedelta(days=safe_days)

    assessments = (
        db.query(AssessmentRecord)
        .filter(AssessmentRecord.user_id == user_id, AssessmentRecord.created_at >= cutoff)  # type: ignore[arg-type]
        .order_by(AssessmentRecord.created_at.desc(), AssessmentRecord.id.desc())
        .limit(10)
        .all()
    )
    active_plan = (
        db.query(Plan)
        .filter(Plan.user_id == user_id, Plan.status == "active")
        .first()
    )
    tasks: List[Dict[str, Any]] = []
    if active_plan is not None:
        task_rows = db.query(PlanTask).filter(PlanTask.plan_id == active_plan.id).all()
        tasks = [
            {
                "id": t.id,
                "title": t.title,
                "habit": t.habit,
                "amount": t.amount,
                "status": t.status,
            }
            for t in task_rows
        ]

    checkins = (
        db.query(Checkin)
        .filter(Checkin.user_id == user_id)
        .order_by(Checkin.date.desc(), Checkin.id.desc())
        .limit(14)
        .all()
    )

    return _tool_result(
        "success",
        data={
            "assessments": [
                {
                    "id": a.id,
                    "created_at": a.created_at.isoformat() if a.created_at else None,
                    "predicted_score": a.predicted_score,
                    "risk_level": a.risk_level,
                    "sleep_hours_per_night": a.sleep_hours_per_night,
                    "avg_daily_usage_hours": a.avg_daily_usage_hours,
                    "daily_unlocks": a.daily_unlocks,
                    "study_hours": a.study_hours,
                    "physical_activity_hours": a.physical_activity_hours,
                    "stress_level": a.stress_level,
                }
                for a in assessments
            ],
            "active_plan": (
                {
                    "id": active_plan.id,
                    "version": active_plan.version,
                    "status": active_plan.status,
                    "tasks": tasks,
                }
                if active_plan is not None
                else None
            ),
            "recent_checkins": [
                {
                    "task_id": c.task_id,
                    "date": c.date.isoformat() if c.date else None,
                    "status": c.status,
                    "obstacle": c.obstacle,
                }
                for c in checkins
            ],
        },
        message=f"Loaded {len(assessments)} recent assessments.",
    )


def _build_model_df(habits: Dict[str, Any]) -> pd.DataFrame:
    country = str(habits.get("country", "India"))
    grouped = country if country in TOP_COUNTRIES else "Other"
    return pd.DataFrame([{
        "Age": int(habits["age"]),
        "Gender": str(habits["gender"]),
        "Country": country,
        "Academic_Level": str(habits["academic_level"]),
        "Most_Used_Platform": str(habits["most_used_platform"]),
        "Purpose_Of_Use": str(habits["purpose_of_use"]),
        "Avg_Daily_Usage_Hours": float(habits["avg_daily_usage_hours"]),
        "Daily_Unlocks": int(habits["daily_unlocks"]),
        "Study_Hours": float(habits["study_hours"]),
        "Physical_Activity_Hours": float(habits["physical_activity_hours"]),
        "Sleep_Hours_Per_Night": float(habits["sleep_hours_per_night"]),
        "Stress_Level": str(habits["stress_level"]),
        "Grouped_country": grouped,
    }])


def predict_wellness(habits: Dict[str, Any]) -> Dict[str, Any]:
    """Runs ML prediction without saving to the database."""
    required = [
        "age",
        "gender",
        "country",
        "academic_level",
        "most_used_platform",
        "purpose_of_use",
        "avg_daily_usage_hours",
        "daily_unlocks",
        "study_hours",
        "physical_activity_hours",
        "sleep_hours_per_night",
        "stress_level",
    ]
    missing = [k for k in required if habits.get(k) in (None, "")]
    if missing:
        return _tool_result(
            "validation_error",
            data={"missing_fields": missing},
            message=f"Missing required habit fields: {', '.join(missing)}",
        )

    try:
        df = _build_model_df(habits)
        raw = float(model.predict(df)[0])
        score = round(max(1.0, min(10.0, raw)), 2)
        risk = classify_risk_level(score)
        warnings = check_training_range_warnings(habits)
        return _tool_result(
            "success",
            data={
                "predicted_score": score,
                "risk_level": risk,
                "typical_error": 0.38,
                "model_version": "2.0.0-regularized",
                "range_warnings": warnings,
            },
            message=f"Estimated score {score}/10 ({risk}). Not saved.",
        )
    except Exception as exc:
        return _tool_result("validation_error", message=f"Invalid habit inputs: {exc}")


def explain_prediction(
    db: Session,
    *,
    user_id: int,
    assessment_id: Optional[int] = None,
    habits: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Returns SHAP feature contributions for a student-owned assessment or provided habits."""
    if assessment_id is not None:
        record = (
            db.query(AssessmentRecord)
            .filter(AssessmentRecord.id == assessment_id, AssessmentRecord.user_id == user_id)
            .first()
        )
        if record is None:
            return _tool_result("not_found", message="Assessment not found.")
        if record.shap_json:
            factors = json.loads(str(record.shap_json))
        else:
            df = _build_model_df({
                "age": record.age,
                "gender": record.gender,
                "country": record.country,
                "academic_level": record.academic_level,
                "most_used_platform": record.most_used_platform,
                "purpose_of_use": record.purpose_of_use,
                "avg_daily_usage_hours": record.avg_daily_usage_hours,
                "daily_unlocks": record.daily_unlocks,
                "study_hours": record.study_hours,
                "physical_activity_hours": record.physical_activity_hours,
                "sleep_hours_per_night": record.sleep_hours_per_night,
                "stress_level": record.stress_level,
            })
            factors = [c.model_dump() for c in shap_service.explain_instance(df)]
        return _tool_result(
            "success",
            data={"assessment_id": record.id, "predicted_score": record.predicted_score, "factors": factors},
            message="Explained saved assessment.",
        )

    if not habits:
        latest = (
            db.query(AssessmentRecord)
            .filter(AssessmentRecord.user_id == user_id)
            .order_by(AssessmentRecord.created_at.desc(), AssessmentRecord.id.desc())
            .first()
        )
        if latest is None:
            return _tool_result("not_found", message="No saved assessment found to explain.")
        return explain_prediction(db, user_id=user_id, assessment_id=int(latest.id))  # type: ignore[arg-type]

    try:
        df = _build_model_df(habits)
        factors = [c.model_dump() for c in shap_service.explain_instance(df)]
        return _tool_result("success", data={"factors": factors}, message="Explained habit profile.")
    except Exception as exc:
        return _tool_result("validation_error", message=f"Cannot explain incomplete habits: {exc}")


def search_guidelines_tool(query: str, topic: Optional[str] = None) -> Dict[str, Any]:
    """Searches verified wellness guidelines; returns empty list when nothing is relevant."""
    results = rag_service.search_by_query(query, topic=topic, top_k=3)
    if not results:
        return _tool_result("success", data={"sources": []}, message="No relevant guideline source found.")
    return _tool_result("success", data={"sources": results}, message=f"Found {len(results)} guideline source(s).")


def evaluate_adherence_tool(
    db: Session,
    *,
    user_id: int,
    plan_id: Optional[int] = None,
    period_days: int = 7,
) -> Dict[str, Any]:
    """Calculates completion rate and obstacle patterns for the student's active or specified plan."""
    target_plan_id = plan_id
    if target_plan_id is None:
        active = db.query(Plan).filter(Plan.user_id == user_id, Plan.status == "active").first()
        if active is None:
            return _tool_result("not_found", message="No active plan found yet.")
        target_plan_id = int(active.id)  # type: ignore[arg-type]

    try:
        start_d = datetime.now(timezone.utc).date() - timedelta(days=max(1, period_days))
        data = calc_adherence(db, user_id=user_id, plan_id=target_plan_id, start_date=start_d)
        return _tool_result("success", data=data, message="Calculated adherence.")
    except Exception:
        return _tool_result("not_found", message="Plan not found.")


def compare_progress(
    db: Session,
    *,
    user_id: int,
    date_from: Optional[str] = None,
    date_to: Optional[str] = None,
) -> Dict[str, Any]:
    """Compares earliest vs latest student assessments (separating habits and score; no causal claim)."""
    query = (
        db.query(AssessmentRecord)
        .filter(AssessmentRecord.user_id == user_id)
        .order_by(AssessmentRecord.created_at.asc(), AssessmentRecord.id.asc())
    )
    rows = query.all()
    if len(rows) < 2:
        return _tool_result(
            "not_found",
            data={"assessment_count": len(rows)},
            message="Need at least two saved assessments to compare progress.",
        )

    first, last = rows[0], rows[-1]
    score_diff = round(float(last.predicted_score) - float(first.predicted_score), 2)
    habit_changes = {
        "sleep_hours_per_night": round(float(last.sleep_hours_per_night) - float(first.sleep_hours_per_night), 2),
        "avg_daily_usage_hours": round(float(last.avg_daily_usage_hours) - float(first.avg_daily_usage_hours), 2),
        "daily_unlocks": int(last.daily_unlocks) - int(first.daily_unlocks),
        "physical_activity_hours": round(float(last.physical_activity_hours) - float(first.physical_activity_hours), 2),
        "study_hours": round(float(last.study_hours) - float(first.study_hours), 2),
    }
    return _tool_result(
        "success",
        data={
            "from_date": first.created_at.isoformat() if first.created_at else date_from,
            "to_date": last.created_at.isoformat() if last.created_at else date_to,
            "earlier_score": first.predicted_score,
            "latest_score": last.predicted_score,
            "score_change": score_diff,
            "habit_changes": habit_changes,
            "note": "Shows changes in habits and estimates separately; does not prove cause.",
        },
        message="Compared earliest and latest assessments.",
    )


# --- Pydantic input schemas (never include user_id!) ---

class _HistoryInput(BaseModel):
    days: int = Field(default=14, ge=1, le=90, description="Number of days of history to load.")
    reason: str = Field(default="Load recent student history.", description="Short reason for this tool call.")


class _PredictInput(BaseModel):
    age: int
    gender: str
    country: str = "India"
    academic_level: str
    most_used_platform: str
    purpose_of_use: str
    avg_daily_usage_hours: float
    daily_unlocks: int
    study_hours: float
    physical_activity_hours: float
    sleep_hours_per_night: float
    stress_level: str
    reason: str = Field(default="Estimate wellness score from confirmed habits.")


class _ExplainInput(BaseModel):
    assessment_id: Optional[int] = Field(default=None, description="Optional saved assessment ID.")
    reason: str = Field(default="Explain what shaped the student's estimate.")


class _SearchInput(BaseModel):
    query: str = Field(..., description="Topic or question to search in verified wellness guidelines.")
    topic: Optional[str] = Field(default=None, description="Optional topic: sleep, screen_time, phones, activity, stress, study, support.")
    reason: str = Field(default="Find verified guideline sources.")


class _AdherenceInput(BaseModel):
    plan_id: Optional[int] = Field(default=None)
    period_days: int = Field(default=7, ge=1, le=90)
    reason: str = Field(default="Check recent task completion.")


class _CompareInput(BaseModel):
    date_from: Optional[str] = Field(default=None)
    date_to: Optional[str] = Field(default=None)
    reason: str = Field(default="Compare earlier and latest estimates.")


def build_read_tools(db: Session, user_id: int) -> List[StructuredTool]:
    """Creates typed LangChain read-only tools bound to the authenticated session's user_id."""

    def _history(days: int = 14, reason: str = "") -> Dict[str, Any]:
        return get_student_history(db, user_id=user_id, days=days)

    def _predict(
        age: int,
        gender: str,
        country: str,
        academic_level: str,
        most_used_platform: str,
        purpose_of_use: str,
        avg_daily_usage_hours: float,
        daily_unlocks: int,
        study_hours: float,
        physical_activity_hours: float,
        sleep_hours_per_night: float,
        stress_level: str,
        reason: str = "",
    ) -> Dict[str, Any]:
        return predict_wellness({
            "age": age,
            "gender": gender,
            "country": country,
            "academic_level": academic_level,
            "most_used_platform": most_used_platform,
            "purpose_of_use": purpose_of_use,
            "avg_daily_usage_hours": avg_daily_usage_hours,
            "daily_unlocks": daily_unlocks,
            "study_hours": study_hours,
            "physical_activity_hours": physical_activity_hours,
            "sleep_hours_per_night": sleep_hours_per_night,
            "stress_level": stress_level,
        })

    def _explain(assessment_id: Optional[int] = None, reason: str = "") -> Dict[str, Any]:
        return explain_prediction(db, user_id=user_id, assessment_id=assessment_id)

    def _search(query: str, topic: Optional[str] = None, reason: str = "") -> Dict[str, Any]:
        return search_guidelines_tool(query=query, topic=topic)

    def _adherence(plan_id: Optional[int] = None, period_days: int = 7, reason: str = "") -> Dict[str, Any]:
        return evaluate_adherence_tool(db, user_id=user_id, plan_id=plan_id, period_days=period_days)

    def _compare(date_from: Optional[str] = None, date_to: Optional[str] = None, reason: str = "") -> Dict[str, Any]:
        return compare_progress(db, user_id=user_id, date_from=date_from, date_to=date_to)

    return [
        StructuredTool.from_function(
            func=_history,
            name="get_student_history",
            description="Read the student's recent saved assessments, active plan, and check-ins.",
            args_schema=_HistoryInput,
        ),
        StructuredTool.from_function(
            func=_predict,
            name="predict_wellness",
            description="Compute a wellness estimate (1-10) from complete, confirmed habit values without saving.",
            args_schema=_PredictInput,
        ),
        StructuredTool.from_function(
            func=_explain,
            name="explain_prediction",
            description="Explain what habit factors shaped a saved assessment.",
            args_schema=_ExplainInput,
        ),
        StructuredTool.from_function(
            func=_search,
            name="search_guidelines",
            description="Search verified public-health wellness guidelines by query and optional topic.",
            args_schema=_SearchInput,
        ),
        StructuredTool.from_function(
            func=_adherence,
            name="evaluate_adherence",
            description="Calculate completion rate and obstacle patterns for the student's active plan.",
            args_schema=_AdherenceInput,
        ),
        StructuredTool.from_function(
            func=_compare,
            name="compare_progress",
            description="Compare habit changes and score changes across saved assessments.",
            args_schema=_CompareInput,
        ),
    ]
