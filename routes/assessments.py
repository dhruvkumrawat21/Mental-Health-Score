import json

from fastapi import APIRouter, Depends, HTTPException, Request, status
from sqlalchemy.orm import Session

from core.database import get_db
from core.security import get_current_user, limiter, verify_same_origin
from models.db_models import AssessmentRecord, User
from models.schemas import PredictionResponse, StudentData
from services.account_service import get_active_consent_version
from services.assessment_service import run_and_save_assessment

router = APIRouter(tags=["Student Assessments"])


@router.post("/api/assessments", response_model=PredictionResponse)
@limiter.limit("30/minute")
def create_student_assessment(
    request: Request,
    data: StudentData,
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
    _: None = Depends(verify_same_origin),
):
    consent_version = get_active_consent_version(db, int(user.id), "ai_processing")  # type: ignore[arg-type]
    if consent_version is None:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Active AI processing consent is required before saving an assessment.",
        )

    return run_and_save_assessment(
        db,
        data,
        user_id=int(user.id),  # type: ignore[arg-type]
        consent_version=consent_version,
    )


@router.get("/api/assessments/latest")
def get_latest_assessment(
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    record = (
        db.query(AssessmentRecord)
        .filter(AssessmentRecord.user_id == user.id)
        .order_by(AssessmentRecord.created_at.desc(), AssessmentRecord.id.desc())
        .first()
    )
    if record is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Assessment not found.")

    return {
        "id": record.id,
        "created_at": record.created_at.isoformat() if record.created_at else None,
        "predicted_score": record.predicted_score,
        "risk_level": record.risk_level,
        "model_version": record.model_version,
        "range_warnings": json.loads(str(record.range_warnings)) if record.range_warnings else [],
        "shap_factors": json.loads(str(record.shap_json)) if record.shap_json else [],
        "sleep_hours": record.sleep_hours_per_night,
        "daily_unlocks": record.daily_unlocks,
        "habits": {field: getattr(record, field) for field in StudentData.model_fields},
    }


@router.get("/api/assessments/{assessment_id}")
def get_assessment_by_id(
    assessment_id: int,
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    record = (
        db.query(AssessmentRecord)
        .filter(AssessmentRecord.id == assessment_id, AssessmentRecord.user_id == user.id)
        .first()
    )
    if record is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Assessment not found.")

    return {
        "id": record.id,
        "created_at": record.created_at.isoformat() if record.created_at else None,
        "predicted_score": record.predicted_score,
        "risk_level": record.risk_level,
        "model_version": record.model_version,
        "range_warnings": json.loads(str(record.range_warnings)) if record.range_warnings else [],
        "shap_factors": json.loads(str(record.shap_json)) if record.shap_json else [],
    }
