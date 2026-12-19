import pandas as pd
from datetime import datetime, timezone
from typing import Optional, cast
from fastapi import FastAPI, Depends, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from slowapi import _rate_limit_exceeded_handler
from slowapi.errors import RateLimitExceeded
from sqlalchemy.orm import Session

from core.config import ALLOWED_ORIGINS, APP_ENV, MODEL_PATH
from core.database import get_db
from core.security import limiter, verify_api_key
from models.db_models import AssessmentRecord, SecurityAuditLog
from models.schemas import (
    StudentData,
    PredictionResponse,
    HealthResponse,
)
from services.sql_benchmark import init_db, run_query_plan_benchmark
from services.shap_explainer import ShapExplainerService
from services.rag_advisor import RagAdvisorService
from services.thresholds import check_training_range_warnings, classify_risk_level

# Initialize Database Tables
init_db()

# Load Core AI Services (Separation of Concerns, single model load)
shap_service = ShapExplainerService(model_path=MODEL_PATH)
model = shap_service.pipeline
rag_service = RagAdvisorService()

top_countries = ['Other', 'India', 'USA', 'Canada', 'Australia', 'UK', 'Germany', 'Mexico', 'Turkey', 'France']

app = FastAPI(
    title="Student Wellness Behavioral Risk Intelligence Platform",
    description="Enterprise predictive ML, Explainable AI (SHAP), and Ground-Truth RAG Cognitive Advisor.",
    version="2.0.0"
)

# Connect SlowAPI Rate Limiter
app.state.limiter = limiter
app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)  # type: ignore[arg-type]

# CORS Middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.middleware("http")
async def audit_logging_middleware(request: Request, call_next):
    """
    Security audit logging middleware: logs client IP, request path, and status code.
    """
    response = await call_next(request)
    try:
        # Non-blocking log persistence
        from core.database import SessionLocal
        with SessionLocal() as db:
            audit = SecurityAuditLog(
                client_ip=request.client.host if request.client else "unknown",
                endpoint=request.url.path,
                method=request.method,
                status_code=response.status_code
            )
            db.add(audit)
            db.commit()
    except Exception:
        pass
    return response


@app.get("/", include_in_schema=False)
def serve_home():
    """Serves the interactive web frontend directly at http://127.0.0.1:8000/"""
    return FileResponse("index.html")

@app.get("/style.css", include_in_schema=False)
def serve_css():
    return FileResponse("style.css", media_type="text/css")

@app.get("/script.js", include_in_schema=False)
def serve_js():
    return FileResponse("script.js", media_type="application/javascript")

@app.get("/api", tags=["System"])
def api_info():
    return {
        "service": "Student Wellness Behavioral Risk Intelligence API",
        "version": "2.0.0",
        "architecture": "FastAPI + Regularized Random Forest + SHAP XAI + RAG Gemini + SQLite B-Tree",
        "documentation": "/docs",
        "healthcheck": "/health"
    }


@app.get("/health", response_model=HealthResponse, tags=["System"])
def health_check(db: Session = Depends(get_db)):
    """
    Enterprise health check endpoint verifying database connectivity and model readiness.
    """
    db_ok = True
    try:
        from sqlalchemy import text
        db.execute(text("SELECT 1"))
    except Exception:
        db_ok = False

    return HealthResponse(
        status="healthy" if db_ok and model is not None else "degraded",
        service="student-wellness-intelligence-api",
        version="2.0.0",
        environment=APP_ENV,
        database_connected=db_ok,
        model_loaded=model is not None,
        timestamp=datetime.now(timezone.utc)
    )


@app.post("/predict", response_model=PredictionResponse, tags=["Inference & Diagnostics"])
@limiter.limit("30/minute")
def predict_and_diagnose(request: Request, data: StudentData, db: Session = Depends(get_db)):
    """
    Full-lifecycle predictive assessment:
    1. Computes ML prediction from regularized Random Forest model.
    2. Runs SHAP TreeExplainer for feature attribution (Explainable AI).
    3. Runs RAG advisor engine to retrieve wellness protocols and generate action plan.
    4. Persists assessment with indexed metadata in SQL database.
    """
    country_group = data.country if data.country in top_countries else "Other"

    input_df = pd.DataFrame([{
        'Age'                       : data.age,
        'Gender'                    : data.gender,
        'Country'                   : data.country,
        'Academic_Level'            : data.academic_level,
        'Most_Used_Platform'        : data.most_used_platform,
        'Purpose_Of_Use'            : data.purpose_of_use,
        'Avg_Daily_Usage_Hours'     : data.avg_daily_usage_hours,
        'Daily_Unlocks'             : data.daily_unlocks,
        'Study_Hours'               : data.study_hours,
        'Physical_Activity_Hours'   : data.physical_activity_hours,
        'Sleep_Hours_Per_Night'     : data.sleep_hours_per_night,
        'Stress_Level'              : data.stress_level,
        'Grouped_country'           : country_group
    }])

    # 1. Model Prediction (Scale 1.0 - 10.0)
    raw_pred = float(model.predict(input_df)[0])
    bounded_score = round(max(1.0, min(10.0, raw_pred)), 2)
    risk_level = classify_risk_level(bounded_score)

    # 2. Explainable AI: SHAP Feature Attribution
    feature_contributions = shap_service.explain_instance(input_df)

    # 3. Ground-Truth SHAP-Ranked RAG & GenAI Wellness Advisor
    student_dict = {
        'age': data.age,
        'sleep_hours_per_night': data.sleep_hours_per_night,
        'daily_unlocks': data.daily_unlocks,
        'avg_daily_usage_hours': data.avg_daily_usage_hours,
        'physical_activity_hours': data.physical_activity_hours,
        'study_hours': data.study_hours,
        'stress_level': data.stress_level
    }
    range_warnings = check_training_range_warnings(student_dict)
    action_plan = rag_service.generate_plan(
        student_dict,
        score=bounded_score,
        shap_contributions=feature_contributions
    )

    # 4. Relational Persistence with B-Tree Indexing
    record = AssessmentRecord(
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
        risk_level=risk_level
    )
    db.add(record)
    db.commit()
    db.refresh(record)

    return PredictionResponse(
        predicted_mental_health_score=bounded_score,
        risk_level=risk_level,
        assessment_id=cast(Optional[int], record.id),
        range_warnings=range_warnings,
        feature_contributions=feature_contributions,
        wellness_action_plan=action_plan,
        model_version="2.0.0-regularized"
    )


@app.get("/api/benchmark-sql", tags=["Performance & Governance"])
def get_sql_benchmark(iterations: int = 30, api_key: str = Depends(verify_api_key)):
    """
    Demonstrates SQL performance tuning via EXPLAIN QUERY PLAN comparing full table scans
    against B-Tree composite indexed lookups. Protected by API Key header.
    """
    return run_query_plan_benchmark(iterations=iterations)


@app.get("/api/assessments/recent", tags=["Performance & Governance"])
def get_recent_assessments(
    limit: int = Query(default=10, ge=1, le=50),
    api_key: str = Depends(verify_api_key),
    db: Session = Depends(get_db),
):
    """
    Fetches recent assessments leveraging the B-Tree index on created_at.
    Protected by admin API key until user accounts are added in Phase 2.
    """
    records = (
        db.query(AssessmentRecord)
        .order_by(AssessmentRecord.created_at.desc())
        .limit(limit)
        .all()
    )
    return [
        {
            "id": r.id,
            "created_at": r.created_at.isoformat() if r.created_at else None,
            "score": r.predicted_score,
            "risk_level": r.risk_level,
            "stress_level": r.stress_level,
            "sleep_hours": r.sleep_hours_per_night,
            "daily_unlocks": r.daily_unlocks
        }
        for r in records
    ]
