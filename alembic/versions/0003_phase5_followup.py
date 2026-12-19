"""Phase 5 tables: weekly reviews, email preferences/logs, plan pause tracking, and job claim columns

Revision ID: 0003_phase5_followup
Revises: 0002_unique_consent
Create Date: 2026-12-19
"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa

revision: str = "0003_phase5_followup"
down_revision: Union[str, Sequence[str], None] = "0002_unique_consent"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    bind = op.get_bind()
    inspector = sa.inspect(bind)
    existing_tables = set(inspector.get_table_names())

    if "plans" in existing_tables:
        plan_cols = {c["name"] for c in inspector.get_columns("plans")}
        with op.batch_alter_table("plans") as batch_op:
            if "paused_at_date" not in plan_cols:
                batch_op.add_column(sa.Column("paused_at_date", sa.Date(), nullable=True))
            if "paused_dates_json" not in plan_cols:
                batch_op.add_column(sa.Column("paused_dates_json", sa.Text(), nullable=True))

    if "scheduled_jobs" in existing_tables:
        job_cols = {c["name"] for c in inspector.get_columns("scheduled_jobs")}
        with op.batch_alter_table("scheduled_jobs") as batch_op:
            if "plan_id" not in job_cols:
                batch_op.add_column(sa.Column("plan_id", sa.Integer(), nullable=True))
                batch_op.create_foreign_key(
                    "fk_scheduled_jobs_plan_id",
                    "plans",
                    ["plan_id"],
                    ["id"],
                    ondelete="CASCADE",
                )
            if "claimed_at" not in job_cols:
                batch_op.add_column(sa.Column("claimed_at", sa.DateTime(), nullable=True))
            if "completed_at" not in job_cols:
                batch_op.add_column(sa.Column("completed_at", sa.DateTime(), nullable=True))
            if "last_error" not in job_cols:
                batch_op.add_column(sa.Column("last_error", sa.String(length=255), nullable=True))
            if "payload_json" not in job_cols:
                batch_op.add_column(sa.Column("payload_json", sa.Text(), nullable=True))

    if "weekly_reviews" not in existing_tables:
        op.create_table(
            "weekly_reviews",
            sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
            sa.Column("user_id", sa.Integer(), nullable=False),
            sa.Column("plan_id", sa.Integer(), nullable=False),
            sa.Column("review_date", sa.Date(), nullable=False),
            sa.Column("numbers_json", sa.Text(), nullable=False),
            sa.Column("finding", sa.String(length=100), nullable=False),
            sa.Column("question_json", sa.Text(), nullable=True),
            sa.Column("obstacle_answer", sa.String(length=100), nullable=True),
            sa.Column("proposed_plan_id", sa.Integer(), nullable=True),
            sa.Column("proposal_type", sa.String(length=50), nullable=False),
            sa.Column("reason", sa.String(length=500), nullable=True),
            sa.Column("explanation", sa.Text(), nullable=True),
            sa.Column("status", sa.String(length=30), nullable=False, server_default="completed"),
            sa.Column("created_at", sa.DateTime(), nullable=False),
            sa.ForeignKeyConstraint(["user_id"], ["users.id"], ondelete="CASCADE"),
            sa.ForeignKeyConstraint(["plan_id"], ["plans.id"], ondelete="CASCADE"),
            sa.ForeignKeyConstraint(["proposed_plan_id"], ["plans.id"], ondelete="SET NULL"),
            sa.PrimaryKeyConstraint("id"),
        )
        op.create_index("ix_weekly_reviews_user_id", "weekly_reviews", ["user_id"])
        op.create_index("ix_weekly_reviews_plan_id", "weekly_reviews", ["plan_id"])
        op.create_index("ix_weekly_reviews_review_date", "weekly_reviews", ["review_date"])
        op.create_index("ix_weekly_reviews_status", "weekly_reviews", ["status"])

    if "email_preferences" not in existing_tables:
        op.create_table(
            "email_preferences",
            sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
            sa.Column("user_id", sa.Integer(), nullable=False),
            sa.Column("enabled", sa.Boolean(), nullable=False, server_default=sa.false()),
            sa.Column("preferred_time", sa.String(length=5), nullable=False, server_default="09:00"),
            sa.Column("quiet_start", sa.String(length=5), nullable=False, server_default="22:00"),
            sa.Column("quiet_end", sa.String(length=5), nullable=False, server_default="08:00"),
            sa.Column("paused_until", sa.Date(), nullable=True),
            sa.Column("updated_at", sa.DateTime(), nullable=False),
            sa.ForeignKeyConstraint(["user_id"], ["users.id"], ondelete="CASCADE"),
            sa.PrimaryKeyConstraint("id"),
            sa.UniqueConstraint("user_id", name="uq_email_preferences_user_id"),
        )

    if "email_logs" not in existing_tables:
        op.create_table(
            "email_logs",
            sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
            sa.Column("user_id", sa.Integer(), nullable=False),
            sa.Column("job_id", sa.Integer(), nullable=True),
            sa.Column("kind", sa.String(length=50), nullable=False),
            sa.Column("status", sa.String(length=30), nullable=False, server_default="pending"),
            sa.Column("provider", sa.String(length=30), nullable=False),
            sa.Column("provider_message_id", sa.String(length=150), nullable=True),
            sa.Column("sent_date", sa.Date(), nullable=True),
            sa.Column("error_code", sa.String(length=100), nullable=True),
            sa.Column("created_at", sa.DateTime(), nullable=False),
            sa.Column("updated_at", sa.DateTime(), nullable=False),
            sa.ForeignKeyConstraint(["user_id"], ["users.id"], ondelete="CASCADE"),
            sa.ForeignKeyConstraint(["job_id"], ["scheduled_jobs.id"], ondelete="SET NULL"),
            sa.PrimaryKeyConstraint("id"),
        )
        op.create_index("ix_email_logs_user_id", "email_logs", ["user_id"])
        op.create_index("ix_email_logs_status", "email_logs", ["status"])
        op.create_index("ix_email_logs_sent_date", "email_logs", ["sent_date"])


def downgrade() -> None:
    op.drop_table("email_logs")
    op.drop_table("email_preferences")
    op.drop_table("weekly_reviews")
    with op.batch_alter_table("scheduled_jobs") as batch_op:
        batch_op.drop_column("payload_json")
        batch_op.drop_column("last_error")
        batch_op.drop_column("completed_at")
        batch_op.drop_column("claimed_at")
        batch_op.drop_column("plan_id")
    with op.batch_alter_table("plans") as batch_op:
        batch_op.drop_column("paused_dates_json")
        batch_op.drop_column("paused_at_date")
