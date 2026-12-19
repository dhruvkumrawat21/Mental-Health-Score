from datetime import datetime, timezone
from sqlalchemy import Column, Integer, Float, String, DateTime, Index
from core.database import Base

class AssessmentRecord(Base):
    """
    Stores longitudinal student wellness assessments with optimized B-Tree indexes
    for high-performance historical queries and risk analytics.
    """
    __tablename__ = "wellness_assessments"

    id                      = Column(Integer, primary_key=True, index=True, autoincrement=True)
    created_at              = Column(DateTime, default=lambda: datetime.now(timezone.utc), index=True)
    age                     = Column(Integer, nullable=False)
    gender                  = Column(String(20), nullable=False)
    country                 = Column(String(50), nullable=False)
    academic_level          = Column(String(50), nullable=False)
    most_used_platform      = Column(String(50), nullable=False)
    purpose_of_use          = Column(String(50), nullable=False)
    avg_daily_usage_hours   = Column(Float, nullable=False)
    daily_unlocks           = Column(Integer, nullable=False)
    study_hours             = Column(Float, nullable=False)
    physical_activity_hours = Column(Float, nullable=False)
    sleep_hours_per_night   = Column(Float, nullable=False)
    stress_level            = Column(String(20), nullable=False)
    
    # Inferred outputs
    predicted_score         = Column(Float, nullable=False, index=True)
    risk_level              = Column(String(20), nullable=False, index=True)

    # Composite B-Tree Indexes for query performance tuning:
    # 1. Speeds up historical date range queries filtered by risk level
    # 2. Speeds up score range queries filtered by stress level
    __table_args__ = (
        Index("idx_created_risk", "created_at", "risk_level"),
        Index("idx_score_stress", "predicted_score", "stress_level")
    )


class SecurityAuditLog(Base):
    """
    Tracks API access, client IP, endpoints, and status codes for security monitoring.
    """
    __tablename__ = "security_audit_logs"

    id          = Column(Integer, primary_key=True, index=True, autoincrement=True)
    timestamp   = Column(DateTime, default=lambda: datetime.now(timezone.utc), index=True)
    client_ip   = Column(String(50), nullable=False)
    endpoint    = Column(String(100), nullable=False)
    method      = Column(String(10), nullable=False)
    status_code = Column(Integer, nullable=False)
