"""Phase 2 core tables and wellness_assessments upgrade

Revision ID: 0001_phase2_core
Revises:
Create Date: 2026-12-19
"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa

revision: str = "0001_phase2_core"
down_revision: Union[str, Sequence[str], None] = None
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    bind = op.get_bind()
    inspector = sa.inspect(bind)
    existing_tables = set(inspector.get_table_names())

    if "users" not in existing_tables:
        op.create_table(
            "users",
            sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
            sa.Column("email", sa.String(length=255), nullable=False),
            sa.Column("password_hash", sa.String(length=255), nullable=False),
            sa.Column("timezone", sa.String(length=64), nullable=False, server_default="Asia/Kolkata"),
            sa.Column("is_18_plus", sa.Boolean(), nullable=False, server_default=sa.false()),
            sa.Column("is_demo", sa.Boolean(), nullable=False, server_default=sa.false()),
            sa.Column("created_at", sa.DateTime(), nullable=False),
            sa.PrimaryKeyConstraint("id"),
        )
        op.create_index("ix_users_id", "users", ["id"], unique=False)
        op.create_index("ix_users_email", "users", ["email"], unique=True)

    if "user_sessions" not in existing_tables:
        op.create_table(
            "user_sessions",
            sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
            sa.Column("user_id", sa.Integer(), nullable=False),
            sa.Column("token_hash", sa.String(length=64), nullable=False),
            sa.Column("expires_at", sa.DateTime(), nullable=False),
            sa.Column("revoked_at", sa.DateTime(), nullable=True),
            sa.Column("created_at", sa.DateTime(), nullable=False),
            sa.ForeignKeyConstraint(["user_id"], ["users.id"], ondelete="CASCADE"),
            sa.PrimaryKeyConstraint("id"),
        )
        op.create_index("ix_user_sessions_id", "user_sessions", ["id"], unique=False)
        op.create_index("ix_user_sessions_user_id", "user_sessions", ["user_id"], unique=False)
        op.create_index("ix_user_sessions_token_hash", "user_sessions", ["token_hash"], unique=True)
        op.create_index("ix_user_sessions_expires_at", "user_sessions", ["expires_at"], unique=False)

    if "consents" not in existing_tables:
        op.create_table(
            "consents",
            sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
            sa.Column("user_id", sa.Integer(), nullable=False),
            sa.Column("type", sa.String(length=50), nullable=False),
            sa.Column("version", sa.String(length=20), nullable=False, server_default="1.0"),
            sa.Column("granted_at", sa.DateTime(), nullable=True),
            sa.Column("withdrawn_at", sa.DateTime(), nullable=True),
            sa.ForeignKeyConstraint(["user_id"], ["users.id"], ondelete="CASCADE"),
            sa.PrimaryKeyConstraint("id"),
        )
        op.create_index("ix_consents_id", "consents", ["id"], unique=False)
        op.create_index("ix_consents_user_id", "consents", ["user_id"], unique=False)
        op.create_index("idx_consents_user_type", "consents", ["user_id", "type"], unique=False)

    if "wellness_assessments" not in existing_tables:
        op.create_table(
            "wellness_assessments",
            sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
            sa.Column("user_id", sa.Integer(), nullable=True),
            sa.Column("created_at", sa.DateTime(), nullable=True),
            sa.Column("age", sa.Integer(), nullable=False),
            sa.Column("gender", sa.String(length=20), nullable=False),
            sa.Column("country", sa.String(length=50), nullable=False),
            sa.Column("academic_level", sa.String(length=50), nullable=False),
            sa.Column("most_used_platform", sa.String(length=50), nullable=False),
            sa.Column("purpose_of_use", sa.String(length=50), nullable=False),
            sa.Column("avg_daily_usage_hours", sa.Float(), nullable=False),
            sa.Column("daily_unlocks", sa.Integer(), nullable=False),
            sa.Column("study_hours", sa.Float(), nullable=False),
            sa.Column("physical_activity_hours", sa.Float(), nullable=False),
            sa.Column("sleep_hours_per_night", sa.Float(), nullable=False),
            sa.Column("stress_level", sa.String(length=20), nullable=False),
            sa.Column("predicted_score", sa.Float(), nullable=False),
            sa.Column("risk_level", sa.String(length=20), nullable=False),
            sa.Column("model_version", sa.String(length=50), nullable=True),
            sa.Column("shap_json", sa.Text(), nullable=True),
            sa.Column("range_warnings", sa.Text(), nullable=True),
            sa.Column("consent_version", sa.String(length=20), nullable=True),
            sa.ForeignKeyConstraint(["user_id"], ["users.id"], ondelete="SET NULL"),
            sa.PrimaryKeyConstraint("id"),
        )
        op.create_index("ix_wellness_assessments_id", "wellness_assessments", ["id"], unique=False)
        op.create_index("ix_wellness_assessments_user_id", "wellness_assessments", ["user_id"], unique=False)
        op.create_index("ix_wellness_assessments_created_at", "wellness_assessments", ["created_at"], unique=False)
        op.create_index("ix_wellness_assessments_predicted_score", "wellness_assessments", ["predicted_score"], unique=False)
        op.create_index("ix_wellness_assessments_risk_level", "wellness_assessments", ["risk_level"], unique=False)
        op.create_index("idx_created_risk", "wellness_assessments", ["created_at", "risk_level"], unique=False)
        op.create_index("idx_score_stress", "wellness_assessments", ["predicted_score", "stress_level"], unique=False)
    else:
        existing_cols = {c["name"] for c in inspector.get_columns("wellness_assessments")}
        existing_indexes = {idx["name"] for idx in inspector.get_indexes("wellness_assessments")}
        with op.batch_alter_table("wellness_assessments") as batch_op:
            if "user_id" not in existing_cols:
                batch_op.add_column(sa.Column("user_id", sa.Integer(), nullable=True))
                batch_op.create_foreign_key(
                    "fk_wellness_assessments_user_id",
                    "users",
                    ["user_id"],
                    ["id"],
                    ondelete="SET NULL",
                )
            if "model_version" not in existing_cols:
                batch_op.add_column(sa.Column("model_version", sa.String(length=50), nullable=True))
            if "shap_json" not in existing_cols:
                batch_op.add_column(sa.Column("shap_json", sa.Text(), nullable=True))
            if "range_warnings" not in existing_cols:
                batch_op.add_column(sa.Column("range_warnings", sa.Text(), nullable=True))
            if "consent_version" not in existing_cols:
                batch_op.add_column(sa.Column("consent_version", sa.String(length=20), nullable=True))
        if "ix_wellness_assessments_user_id" not in existing_indexes:
            op.create_index("ix_wellness_assessments_user_id", "wellness_assessments", ["user_id"], unique=False)

    if "plans" not in existing_tables:
        op.create_table(
            "plans",
            sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
            sa.Column("user_id", sa.Integer(), nullable=False),
            sa.Column("parent_plan_id", sa.Integer(), nullable=True),
            sa.Column("version", sa.Integer(), nullable=False, server_default="1"),
            sa.Column("goal_json", sa.Text(), nullable=False),
            sa.Column("status", sa.String(length=30), nullable=False, server_default="draft"),
            sa.Column("start_date", sa.Date(), nullable=True),
            sa.Column("end_date", sa.Date(), nullable=True),
            sa.Column("reason", sa.String(length=500), nullable=True),
            sa.Column("idempotency_key", sa.String(length=100), nullable=True),
            sa.Column("created_at", sa.DateTime(), nullable=False),
            sa.ForeignKeyConstraint(["parent_plan_id"], ["plans.id"], ondelete="SET NULL"),
            sa.ForeignKeyConstraint(["user_id"], ["users.id"], ondelete="CASCADE"),
            sa.PrimaryKeyConstraint("id"),
            sa.UniqueConstraint("idempotency_key"),
        )
        op.create_index("ix_plans_id", "plans", ["id"], unique=False)
        op.create_index("ix_plans_user_id", "plans", ["user_id"], unique=False)
        op.create_index("ix_plans_status", "plans", ["status"], unique=False)
        op.create_index("idx_plans_user_status", "plans", ["user_id", "status"], unique=False)
        op.create_index(
            "uq_one_active_plan_per_user",
            "plans",
            ["user_id"],
            unique=True,
            sqlite_where=sa.text("status = 'active'"),
            postgresql_where=sa.text("status = 'active'"),
        )

    if "plan_tasks" not in existing_tables:
        op.create_table(
            "plan_tasks",
            sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
            sa.Column("plan_id", sa.Integer(), nullable=False),
            sa.Column("title", sa.String(length=200), nullable=False),
            sa.Column("description", sa.Text(), nullable=True),
            sa.Column("habit", sa.String(length=100), nullable=False),
            sa.Column("amount", sa.String(length=100), nullable=True),
            sa.Column("cadence", sa.String(length=50), nullable=False, server_default="daily"),
            sa.Column("preferred_time", sa.String(length=50), nullable=True),
            sa.Column("source_ids", sa.Text(), nullable=True),
            sa.Column("status", sa.String(length=30), nullable=False, server_default="active"),
            sa.ForeignKeyConstraint(["plan_id"], ["plans.id"], ondelete="CASCADE"),
            sa.PrimaryKeyConstraint("id"),
        )
        op.create_index("ix_plan_tasks_id", "plan_tasks", ["id"], unique=False)
        op.create_index("ix_plan_tasks_plan_id", "plan_tasks", ["plan_id"], unique=False)
        op.create_index("ix_plan_tasks_status", "plan_tasks", ["status"], unique=False)

    if "checkins" not in existing_tables:
        op.create_table(
            "checkins",
            sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
            sa.Column("user_id", sa.Integer(), nullable=False),
            sa.Column("task_id", sa.Integer(), nullable=False),
            sa.Column("date", sa.Date(), nullable=False),
            sa.Column("status", sa.String(length=20), nullable=False),
            sa.Column("obstacle", sa.String(length=100), nullable=True),
            sa.Column("note", sa.Text(), nullable=True),
            sa.Column("idempotency_key", sa.String(length=100), nullable=True),
            sa.Column("created_at", sa.DateTime(), nullable=False),
            sa.ForeignKeyConstraint(["task_id"], ["plan_tasks.id"], ondelete="CASCADE"),
            sa.ForeignKeyConstraint(["user_id"], ["users.id"], ondelete="CASCADE"),
            sa.PrimaryKeyConstraint("id"),
            sa.UniqueConstraint("idempotency_key"),
            sa.UniqueConstraint("task_id", "date", name="uq_checkin_task_date"),
        )
        op.create_index("ix_checkins_id", "checkins", ["id"], unique=False)
        op.create_index("ix_checkins_user_id", "checkins", ["user_id"], unique=False)
        op.create_index("ix_checkins_task_id", "checkins", ["task_id"], unique=False)
        op.create_index("idx_checkins_user_date", "checkins", ["user_id", "date"], unique=False)

    if "approvals" not in existing_tables:
        op.create_table(
            "approvals",
            sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
            sa.Column("user_id", sa.Integer(), nullable=False),
            sa.Column("plan_id", sa.Integer(), nullable=False),
            sa.Column("plan_version", sa.Integer(), nullable=False),
            sa.Column("decision", sa.String(length=30), nullable=False),
            sa.Column("decided_at", sa.DateTime(), nullable=False),
            sa.Column("idempotency_key", sa.String(length=100), nullable=True),
            sa.ForeignKeyConstraint(["plan_id"], ["plans.id"], ondelete="CASCADE"),
            sa.ForeignKeyConstraint(["user_id"], ["users.id"], ondelete="CASCADE"),
            sa.PrimaryKeyConstraint("id"),
            sa.UniqueConstraint("idempotency_key"),
        )
        op.create_index("ix_approvals_id", "approvals", ["id"], unique=False)
        op.create_index("ix_approvals_user_id", "approvals", ["user_id"], unique=False)
        op.create_index("ix_approvals_plan_id", "approvals", ["plan_id"], unique=False)

    if "agent_runs" not in existing_tables:
        op.create_table(
            "agent_runs",
            sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
            sa.Column("user_id", sa.Integer(), nullable=False),
            sa.Column("thread_id", sa.String(length=100), nullable=False),
            sa.Column("trigger", sa.String(length=30), nullable=False),
            sa.Column("intent", sa.String(length=50), nullable=True),
            sa.Column("status", sa.String(length=30), nullable=False),
            sa.Column("started_at", sa.DateTime(), nullable=False),
            sa.Column("ended_at", sa.DateTime(), nullable=True),
            sa.Column("tokens", sa.Integer(), nullable=False, server_default="0"),
            sa.ForeignKeyConstraint(["user_id"], ["users.id"], ondelete="CASCADE"),
            sa.PrimaryKeyConstraint("id"),
        )
        op.create_index("ix_agent_runs_id", "agent_runs", ["id"], unique=False)
        op.create_index("ix_agent_runs_user_id", "agent_runs", ["user_id"], unique=False)
        op.create_index("ix_agent_runs_thread_id", "agent_runs", ["thread_id"], unique=False)
        op.create_index("ix_agent_runs_status", "agent_runs", ["status"], unique=False)

    if "tool_calls" not in existing_tables:
        op.create_table(
            "tool_calls",
            sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
            sa.Column("run_id", sa.Integer(), nullable=False),
            sa.Column("tool", sa.String(length=100), nullable=False),
            sa.Column("reason", sa.String(length=500), nullable=True),
            sa.Column("status", sa.String(length=30), nullable=False),
            sa.Column("duration_ms", sa.Integer(), nullable=False, server_default="0"),
            sa.Column("error_code", sa.String(length=50), nullable=True),
            sa.Column("source_ids", sa.Text(), nullable=True),
            sa.ForeignKeyConstraint(["run_id"], ["agent_runs.id"], ondelete="CASCADE"),
            sa.PrimaryKeyConstraint("id"),
        )
        op.create_index("ix_tool_calls_id", "tool_calls", ["id"], unique=False)
        op.create_index("ix_tool_calls_run_id", "tool_calls", ["run_id"], unique=False)
        op.create_index("ix_tool_calls_status", "tool_calls", ["status"], unique=False)

    if "scheduled_jobs" not in existing_tables:
        op.create_table(
            "scheduled_jobs",
            sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
            sa.Column("user_id", sa.Integer(), nullable=False),
            sa.Column("type", sa.String(length=50), nullable=False),
            sa.Column("due_at", sa.DateTime(), nullable=False),
            sa.Column("status", sa.String(length=30), nullable=False, server_default="pending"),
            sa.Column("idempotency_key", sa.String(length=150), nullable=False),
            sa.Column("attempts", sa.Integer(), nullable=False, server_default="0"),
            sa.Column("created_at", sa.DateTime(), nullable=False),
            sa.ForeignKeyConstraint(["user_id"], ["users.id"], ondelete="CASCADE"),
            sa.PrimaryKeyConstraint("id"),
            sa.UniqueConstraint("idempotency_key"),
        )
        op.create_index("ix_scheduled_jobs_id", "scheduled_jobs", ["id"], unique=False)
        op.create_index("ix_scheduled_jobs_user_id", "scheduled_jobs", ["user_id"], unique=False)
        op.create_index("ix_scheduled_jobs_due_at", "scheduled_jobs", ["due_at"], unique=False)
        op.create_index("ix_scheduled_jobs_status", "scheduled_jobs", ["status"], unique=False)
        op.create_index("idx_jobs_user_due_status", "scheduled_jobs", ["user_id", "due_at", "status"], unique=False)

    if "security_audit_logs" not in existing_tables:
        op.create_table(
            "security_audit_logs",
            sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
            sa.Column("timestamp", sa.DateTime(), nullable=True),
            sa.Column("client_ip", sa.String(length=50), nullable=False),
            sa.Column("endpoint", sa.String(length=100), nullable=False),
            sa.Column("method", sa.String(length=10), nullable=False),
            sa.Column("status_code", sa.Integer(), nullable=False),
            sa.PrimaryKeyConstraint("id"),
        )
        op.create_index("ix_security_audit_logs_id", "security_audit_logs", ["id"], unique=False)
        op.create_index("ix_security_audit_logs_timestamp", "security_audit_logs", ["timestamp"], unique=False)


def downgrade() -> None:
    pass
