import json
from typing import Optional

import pandas as pd
from sqlalchemy.orm import Session

from core.config import MODEL_PATH
from models.db_models import AssessmentRecord
from models.schemas import PredictionResponse, StudentData
from services.rag_advisor import RagAdvisorService
from services.shap_explainer import ShapExplainerService
from services.thresholds import check_training_range_warnings, classify_risk_level

TOP_COUNTRIES = [
    "Other", "India", "USA", "Canada", "Australia",
    "UK", "Germany", "Mexico", "Turkey", "France",
]

shap_service = ShapExplainerService(model_path=MODEL_PATH)
model = shap_service.pipeline
rag_service = RagAdvisorService()


def run_and_save_assessment(
    db: Session,
    data: StudentData,
    *,
    user_id: Optional[int] = None,
    consent_version: Optional[str] = None,
) -> PredictionResponse:
    country_group = data.country if data.country in TOP_COUNTRIES else "Other"
    input_df = pd.DataFrame([{
        "Age": data.age,
        "Gender": data.gender,
        "Country": data.country,
        "Academic_Level": data.academic_level,
        "Most_Used_Platform": data.most_used_platform,
        "Purpose_Of_Use": data.purpose_of_use,
        "Avg_Daily_Usage_Hours": data.avg_daily_usage_hours,
        "Daily_Unlocks": data.daily_unlocks,
        "Study_Hours": data.study_hours,
        "Physical_Activity_Hours": data.physical_activity_hours,
        "Sleep_Hours_Per_Night": data.sleep_hours_per_night,
        "Stress_Level": data.stress_level,
        "Grouped_country": country_group,
    }])

    raw_pred = float(model.predict(input_df)[0])
    bounded_score = round(max(1.0, min(10.0, raw_pred)), 2)
    risk_level = classify_risk_level(bounded_score)
    feature_contributions = shap_service.explain_instance(input_df)

    student_dict = {
        "age": data.age,
        "sleep_hours_per_night": data.sleep_hours_per_night,
        "daily_unlocks": data.daily_unlocks,
        "avg_daily_usage_hours": data.avg_daily_usage_hours,
        "physical_activity_hours": data.physical_activity_hours,
        "study_hours": data.study_hours,
        "stress_level": data.stress_level,
    }
    range_warnings = check_training_range_warnings(student_dict)
    action_plan = rag_service.generate_plan(
        student_dict,
        score=bounded_score,
        shap_contributions=feature_contributions,
    )

    model_version = "2.0.0-regularized"
    record = AssessmentRecord(
        user_id=user_id,
        age=data.age,
        gender=data.gender,
        country=data.country,
        academic_level=data.academic_level,
        most_used_platform=data.most_used_platform,
        purpose_of_use=data.purpose_of_use,
        avg_daily_usage_hours=data.avg_daily_usage_hours,
        daily_unlocks=data.daily_unlocks,
        study_hours=data.study_hours,
        physical_activity_hours=data.physical_activity_hours,
        sleep_hours_per_night=data.sleep_hours_per_night,
        stress_level=data.stress_level,
        predicted_score=bounded_score,
        risk_level=risk_level,
        model_version=model_version,
        shap_json=json.dumps([c.model_dump() for c in feature_contributions]),
        range_warnings=json.dumps(range_warnings),
        consent_version=consent_version,
    )
    db.add(record)
    db.commit()
    db.refresh(record)

    return PredictionResponse(
        predicted_mental_health_score=bounded_score,
        risk_level=risk_level,
        assessment_id=int(record.id),  # type: ignore[arg-type]
        range_warnings=range_warnings,
        feature_contributions=feature_contributions,
        wellness_action_plan=action_plan,
        model_version=model_version,
    )
