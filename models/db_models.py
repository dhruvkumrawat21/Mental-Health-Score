from datetime import datetime, timezone
from sqlalchemy import (
    Boolean,
    Column,
    Date,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    UniqueConstraint,
    text,
)
from core.database import Base


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


class User(Base):
    __tablename__ = "users"

    id            = Column(Integer, primary_key=True, index=True, autoincrement=True)
    email         = Column(String(255), unique=True, nullable=False, index=True)
    password_hash = Column(String(255), nullable=False)
    timezone      = Column(String(64), nullable=False, default="Asia/Kolkata")
    is_18_plus    = Column(Boolean, nullable=False, default=False)
    is_demo       = Column(Boolean, nullable=False, default=False)
    created_at    = Column(DateTime, default=_utc_now, nullable=False)


class UserSession(Base):
    __tablename__ = "user_sessions"

    id         = Column(Integer, primary_key=True, index=True, autoincrement=True)
    user_id    = Column(Integer, ForeignKey("users.id", ondelete="CASCADE"), nullable=False, index=True)
    token_hash = Column(String(64), unique=True, nullable=False, index=True)
    expires_at = Column(DateTime, nullable=False, index=True)
    revoked_at = Column(DateTime, nullable=True)
    created_at = Column(DateTime, default=_utc_now, nullable=False)


class Consent(Base):
    __tablename__ = "consents"

    id           = Column(Integer, primary_key=True, index=True, autoincrement=True)
    user_id      = Column(Integer, ForeignKey("users.id", ondelete="CASCADE"), nullable=False, index=True)
    type         = Column(String(50), nullable=False)
    version      = Column(String(20), nullable=False, default="1.0")
    granted_at   = Column(DateTime, nullable=True)
    withdrawn_at = Column(DateTime, nullable=True)

    __table_args__ = (
        UniqueConstraint("user_id", "type", name="uq_consents_user_type"),
        Index("idx_consents_user_type", "user_id", "type"),
    )


class AssessmentRecord(Base):
    """
    Stores longitudinal student wellness assessments with optimized B-Tree indexes.
    Legacy unauthenticated rows have user_id=NULL and are never exposed to students.
    """
    __tablename__ = "wellness_assessments"

    id                      = Column(Integer, primary_key=True, index=True, autoincrement=True)
    user_id                 = Column(Integer, ForeignKey("users.id", ondelete="SET NULL"), nullable=True, index=True)
    created_at              = Column(DateTime, default=_utc_now, index=True)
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

    # Inferred outputs & metadata
    predicted_score         = Column(Float, nullable=False, index=True)
    risk_level              = Column(String(20), nullable=False, index=True)
    model_version           = Column(String(50), nullable=True)
    shap_json               = Column(Text, nullable=True)
    range_warnings          = Column(Text, nullable=True)
    consent_version         = Column(String(20), nullable=True)

    __table_args__ = (
        Index("idx_created_risk", "created_at", "risk_level"),
        Index("idx_score_stress", "predicted_score", "stress_level"),
    )


class Plan(Base):
    __tablename__ = "plans"

    id              = Column(Integer, primary_key=True, index=True, autoincrement=True)
    user_id         = Column(Integer, ForeignKey("users.id", ondelete="CASCADE"), nullable=False, index=True)
    parent_plan_id  = Column(Integer, ForeignKey("plans.id", ondelete="SET NULL"), nullable=True)
    version         = Column(Integer, nullable=False, default=1)
    goal_json       = Column(Text, nullable=False)
    status          = Column(String(30), nullable=False, default="draft", index=True)
    start_date        = Column(Date, nullable=True)
    end_date          = Column(Date, nullable=True)
    paused_at_date    = Column(Date, nullable=True)
    paused_dates_json = Column(Text, nullable=True)
    reason            = Column(String(500), nullable=True)
    idempotency_key = Column(String(100), unique=True, nullable=True)
    created_at      = Column(DateTime, default=_utc_now, nullable=False)

    __table_args__ = (
        Index(
            "uq_one_active_plan_per_user",
            "user_id",
            unique=True,
            sqlite_where=text("status = 'active'"),
            postgresql_where=text("status = 'active'"),
        ),
        Index("idx_plans_user_status", "user_id", "status"),
    )


class PlanTask(Base):
    __tablename__ = "plan_tasks"

    id             = Column(Integer, primary_key=True, index=True, autoincrement=True)
    plan_id        = Column(Integer, ForeignKey("plans.id", ondelete="CASCADE"), nullable=False, index=True)
    title          = Column(String(200), nullable=False)
    description    = Column(Text, nullable=True)
    habit          = Column(String(100), nullable=False)
    amount         = Column(String(100), nullable=True)
    cadence        = Column(String(50), nullable=False, default="daily")
    preferred_time = Column(String(50), nullable=True)
    source_ids     = Column(Text, nullable=True)
    status         = Column(String(30), nullable=False, default="active", index=True)


class Checkin(Base):
    __tablename__ = "checkins"

    id              = Column(Integer, primary_key=True, index=True, autoincrement=True)
    user_id         = Column(Integer, ForeignKey("users.id", ondelete="CASCADE"), nullable=False, index=True)
    task_id         = Column(Integer, ForeignKey("plan_tasks.id", ondelete="CASCADE"), nullable=False, index=True)
    date            = Column(Date, nullable=False)
    status          = Column(String(20), nullable=False)
    obstacle        = Column(String(100), nullable=True)
    note            = Column(Text, nullable=True)
    idempotency_key = Column(String(100), unique=True, nullable=True)
    created_at      = Column(DateTime, default=_utc_now, nullable=False)

    __table_args__ = (
        UniqueConstraint("task_id", "date", name="uq_checkin_task_date"),
        Index("idx_checkins_user_date", "user_id", "date"),
    )


class Approval(Base):
    __tablename__ = "approvals"

    id              = Column(Integer, primary_key=True, index=True, autoincrement=True)
    user_id         = Column(Integer, ForeignKey("users.id", ondelete="CASCADE"), nullable=False, index=True)
    plan_id         = Column(Integer, ForeignKey("plans.id", ondelete="CASCADE"), nullable=False, index=True)
    plan_version    = Column(Integer, nullable=False)
    decision        = Column(String(30), nullable=False)
    decided_at      = Column(DateTime, default=_utc_now, nullable=False)
    idempotency_key = Column(String(100), unique=True, nullable=True)


class AgentRun(Base):
    __tablename__ = "agent_runs"

    id         = Column(Integer, primary_key=True, index=True, autoincrement=True)
    user_id    = Column(Integer, ForeignKey("users.id", ondelete="CASCADE"), nullable=False, index=True)
    thread_id  = Column(String(100), nullable=False, index=True)
    trigger    = Column(String(30), nullable=False)
    intent     = Column(String(50), nullable=True)
    status     = Column(String(30), nullable=False, index=True)
    started_at = Column(DateTime, default=_utc_now, nullable=False)
    ended_at   = Column(DateTime, nullable=True)
    tokens     = Column(Integer, nullable=False, default=0)


class ToolCall(Base):
    __tablename__ = "tool_calls"

    id          = Column(Integer, primary_key=True, index=True, autoincrement=True)
    run_id      = Column(Integer, ForeignKey("agent_runs.id", ondelete="CASCADE"), nullable=False, index=True)
    tool        = Column(String(100), nullable=False)
    reason      = Column(String(500), nullable=True)
    status      = Column(String(30), nullable=False, index=True)
    duration_ms = Column(Integer, nullable=False, default=0)
    error_code  = Column(String(50), nullable=True)
    source_ids  = Column(Text, nullable=True)


class ScheduledJob(Base):
    __tablename__ = "scheduled_jobs"

    id              = Column(Integer, primary_key=True, index=True, autoincrement=True)
    user_id         = Column(Integer, ForeignKey("users.id", ondelete="CASCADE"), nullable=False, index=True)
    plan_id         = Column(Integer, ForeignKey("plans.id", ondelete="CASCADE"), nullable=True, index=True)
    type            = Column(String(50), nullable=False)
    due_at          = Column(DateTime, nullable=False, index=True)
    status          = Column(String(30), nullable=False, default="pending", index=True)
    idempotency_key = Column(String(150), unique=True, nullable=False)
    attempts        = Column(Integer, nullable=False, default=0)
    claimed_at      = Column(DateTime, nullable=True)
    completed_at    = Column(DateTime, nullable=True)
    last_error      = Column(String(255), nullable=True)
    payload_json    = Column(Text, nullable=True)
    created_at      = Column(DateTime, default=_utc_now, nullable=False)

    __table_args__ = (
        Index("idx_jobs_user_due_status", "user_id", "due_at", "status"),
    )


class WeeklyReview(Base):
    __tablename__ = "weekly_reviews"

    id               = Column(Integer, primary_key=True, index=True, autoincrement=True)
    user_id          = Column(Integer, ForeignKey("users.id", ondelete="CASCADE"), nullable=False, index=True)
    plan_id          = Column(Integer, ForeignKey("plans.id", ondelete="CASCADE"), nullable=False, index=True)
    job_id           = Column(Integer, ForeignKey("scheduled_jobs.id", ondelete="SET NULL"), nullable=True, unique=True)
    review_date      = Column(Date, nullable=False, index=True)
    numbers_json     = Column(Text, nullable=False)
    finding          = Column(String(100), nullable=False)
    question_json    = Column(Text, nullable=True)
    obstacle_answer  = Column(String(100), nullable=True)
    answered_at      = Column(DateTime, nullable=True)
    proposed_plan_id = Column(Integer, ForeignKey("plans.id", ondelete="SET NULL"), nullable=True)
    proposal_type    = Column(String(50), nullable=False)
    reason           = Column(String(500), nullable=True)
    explanation      = Column(Text, nullable=True)
    status           = Column(String(30), nullable=False, default="completed", index=True)
    created_at       = Column(DateTime, default=_utc_now, nullable=False)


class EmailPreference(Base):
    __tablename__ = "email_preferences"

    id             = Column(Integer, primary_key=True, index=True, autoincrement=True)
    user_id        = Column(Integer, ForeignKey("users.id", ondelete="CASCADE"), nullable=False, unique=True)
    enabled        = Column(Boolean, nullable=False, default=False)
    preferred_time = Column(String(5), nullable=False, default="09:00")
    quiet_start    = Column(String(5), nullable=False, default="22:00")
    quiet_end      = Column(String(5), nullable=False, default="08:00")
    paused_until   = Column(Date, nullable=True)
    updated_at     = Column(DateTime, default=_utc_now, nullable=False)


class EmailLog(Base):
    __tablename__ = "email_logs"

    id                  = Column(Integer, primary_key=True, index=True, autoincrement=True)
    user_id             = Column(Integer, ForeignKey("users.id", ondelete="CASCADE"), nullable=False, index=True)
    job_id              = Column(Integer, ForeignKey("scheduled_jobs.id", ondelete="SET NULL"), nullable=True)
    kind                = Column(String(50), nullable=False)
    status              = Column(String(30), nullable=False, default="pending", index=True)
    provider            = Column(String(30), nullable=False)
    provider_message_id = Column(String(150), nullable=True)
    sent_date           = Column(Date, nullable=True, index=True)
    error_code          = Column(String(100), nullable=True)
    created_at          = Column(DateTime, default=_utc_now, nullable=False)
    updated_at          = Column(DateTime, default=_utc_now, nullable=False)


class SecurityAuditLog(Base):
    """
    Tracks API access, client IP, endpoints, and status codes for security monitoring.
    """
    __tablename__ = "security_audit_logs"

    id          = Column(Integer, primary_key=True, index=True, autoincrement=True)
    timestamp   = Column(DateTime, default=_utc_now, index=True)
    client_ip   = Column(String(50), nullable=False)
    endpoint    = Column(String(100), nullable=False)
    method      = Column(String(10), nullable=False)
    status_code = Column(Integer, nullable=False)


class StudyEvent(Base):
    __tablename__ = "study_events"

    id                      = Column(Integer, primary_key=True, index=True, autoincrement=True)
    user_id                 = Column(Integer, ForeignKey("users.id", ondelete="CASCADE"), nullable=False, index=True)
    title                   = Column(String(80), nullable=False)
    start_date              = Column(Date, nullable=False, index=True)
    end_date                = Column(Date, nullable=False, index=True)
    lighter_offered_plan_id = Column(Integer, ForeignKey("plans.id", ondelete="SET NULL"), nullable=True)
    lighter_status          = Column(String(30), nullable=True)
    restore_offered         = Column(Boolean, nullable=False, default=False)
    created_at              = Column(DateTime, default=_utc_now, nullable=False)


class StudentMemory(Base):
    __tablename__ = "student_memory"

    id            = Column(Integer, primary_key=True, index=True, autoincrement=True)
    user_id       = Column(Integer, ForeignKey("users.id", ondelete="CASCADE"), nullable=False, index=True)
    kind          = Column(String(30), nullable=False)
    fact          = Column(String(160), nullable=False)
    source_run_id = Column(Integer, ForeignKey("agent_runs.id", ondelete="SET NULL"), nullable=True)
    confirmed_at  = Column(DateTime, default=_utc_now, nullable=False)
    created_at    = Column(DateTime, default=_utc_now, nullable=False)

    __table_args__ = (
        UniqueConstraint("user_id", "kind", "fact", name="uq_student_memory_user_kind_fact"),
    )


class Feedback(Base):
    __tablename__ = "feedback"

    id          = Column(Integer, primary_key=True, index=True, autoincrement=True)
    user_id     = Column(Integer, ForeignKey("users.id", ondelete="CASCADE"), nullable=False, index=True)
    target_type = Column(String(20), nullable=False)
    target_id   = Column(Integer, nullable=False)
    helpful     = Column(Boolean, nullable=False)
    reason      = Column(String(40), nullable=True)
    created_at  = Column(DateTime, default=_utc_now, nullable=False)
    updated_at  = Column(DateTime, default=_utc_now, nullable=False)

    __table_args__ = (
        UniqueConstraint("user_id", "target_type", "target_id", name="uq_feedback_user_target"),
    )
