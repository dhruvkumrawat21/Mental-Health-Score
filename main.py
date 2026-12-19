from contextlib import asynccontextmanager
from datetime import datetime, timezone

from pathlib import Path
from fastapi import Depends, FastAPI, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from slowapi import _rate_limit_exceeded_handler
from slowapi.errors import RateLimitExceeded
from sqlalchemy import text
from sqlalchemy.orm import Session

from core.config import ALLOWED_ORIGINS, APP_ENV
from core.database import SessionLocal, get_db, run_migrations
from core.security import limiter, verify_api_key
from models.db_models import AssessmentRecord, SecurityAuditLog
from models.schemas import HealthResponse, PredictionResponse, StudentData
from routes.agent import router as agent_router
from routes.assessments import router as assessments_router
from routes.auth import router as auth_router
from routes.extras import router as extras_router
from routes.followup import router as followup_router
from routes.plans import router as plans_router
from routes.reminders import router as reminders_router
from services.agent_graph import mark_unfinished_runs_failed, prepare_checkpoint_tables
from services.assessment_service import model, run_and_save_assessment
from services.auth_service import ensure_demo_user
from services.sql_benchmark import run_query_plan_benchmark


@asynccontextmanager
async def lifespan(_: FastAPI):
    run_migrations()
    prepare_checkpoint_tables()
    with SessionLocal() as db:
        mark_unfinished_runs_failed(db)
        ensure_demo_user(db)
    yield


app = FastAPI(
    title="Student Wellness Behavioral Risk Intelligence Platform",
    description="Predictive ML, Explainable AI (SHAP), and Grounded RAG Wellness Advisor.",
    version="2.0.0",
    lifespan=lifespan,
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
    """Security audit logging middleware: logs client IP, request path, and status code."""
    response = await call_next(request)
    try:
        with SessionLocal() as db:
            audit = SecurityAuditLog(
                client_ip=request.client.host if request.client else "unknown",
                endpoint=request.url.path,
                method=request.method,
                status_code=response.status_code,
            )
            db.add(audit)
            db.commit()
    except Exception:
        pass
    return response


app.include_router(auth_router)
app.include_router(agent_router)
app.include_router(plans_router)
app.include_router(followup_router)
app.include_router(reminders_router)
app.include_router(extras_router)


_NO_CACHE = {"Cache-Control": "no-cache"}


@app.get("/", include_in_schema=False)
def serve_home():
    """Serves the interactive web frontend directly at http://127.0.0.1:8000/"""
    return FileResponse("index.html", headers=_NO_CACHE)


@app.get("/style.css", include_in_schema=False)
def serve_css():
    return FileResponse("style.css", media_type="text/css", headers=_NO_CACHE)


@app.get("/js/{file_path:path}", include_in_schema=False)
def serve_js_module(file_path: str):
    js_root = Path("js").resolve()
    target = (js_root / file_path).resolve()
    if not str(target).startswith(str(js_root)) or not target.is_file() or target.suffix != ".js":
        raise HTTPException(status_code=404, detail="Not found")
    return FileResponse(target, media_type="application/javascript", headers=_NO_CACHE)


@app.get("/api", tags=["System"])
def api_info():
    return {
        "service": "Student Wellness Behavioral Risk Intelligence API",
        "version": "2.0.0",
        "architecture": "FastAPI + Regularized Random Forest + SHAP XAI + RAG Gemini + Alembic DB",
        "documentation": "/docs",
        "healthcheck": "/health",
    }


@app.get("/health", response_model=HealthResponse, tags=["System"])
def health_check(db: Session = Depends(get_db)):
    """Health check endpoint verifying database connectivity and model readiness."""
    db_ok = True
    try:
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
        timestamp=datetime.now(timezone.utc),
    )


@app.post("/predict", response_model=PredictionResponse, tags=["Inference & Diagnostics"])
@limiter.limit("30/minute")
def predict_and_diagnose(request: Request, data: StudentData, db: Session = Depends(get_db)):
    """
    Public predictive assessment (preserved for unauthenticated /predict compatibility):
    1. Computes ML estimate from regularized Random Forest model.
    2. Runs SHAP TreeExplainer for feature attribution.
    3. Runs RAG advisor engine to retrieve wellness protocols and generate action plan.
    4. Persists anonymous assessment (user_id=NULL) in SQL database.
    """
    return run_and_save_assessment(db, data, user_id=None)


@app.get("/api/benchmark-sql", tags=["Performance & Governance"])
def get_sql_benchmark(iterations: int = 30, api_key: str = Depends(verify_api_key)):
    """
    Demonstrates SQL performance tuning via EXPLAIN QUERY PLAN comparing full table scans
    against B-Tree composite indexed lookups in an isolated temp DB. Protected by API Key.
    """
    return run_query_plan_benchmark(iterations=iterations)


@app.get("/api/assessments/recent", tags=["Performance & Governance"])
def get_recent_assessments(
    limit: int = Query(default=10, ge=1, le=50),
    api_key: str = Depends(verify_api_key),
    db: Session = Depends(get_db),
):
    """Fetches recent assessments (admin-only, max 50)."""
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
            "daily_unlocks": r.daily_unlocks,
        }
        for r in records
    ]


app.include_router(assessments_router)
