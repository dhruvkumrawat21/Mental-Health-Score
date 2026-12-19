"""Phase 5 fixes: unique job_id and answered_at on weekly_reviews

Revision ID: 0004_phase5_fixes
Revises: 0003_phase5_followup
Create Date: 2026-12-19
"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa

revision: str = "0004_phase5_fixes"
down_revision: Union[str, Sequence[str], None] = "0003_phase5_followup"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    bind = op.get_bind()
    inspector = sa.inspect(bind)
    if "weekly_reviews" not in set(inspector.get_table_names()):
        return

    cols = {c["name"] for c in inspector.get_columns("weekly_reviews")}
    existing_uqs = {uq["name"] for uq in inspector.get_unique_constraints("weekly_reviews")}
    with op.batch_alter_table("weekly_reviews") as batch_op:
        if "job_id" not in cols:
            batch_op.add_column(sa.Column("job_id", sa.Integer(), nullable=True))
            batch_op.create_foreign_key(
                "fk_weekly_reviews_job_id",
                "scheduled_jobs",
                ["job_id"],
                ["id"],
                ondelete="SET NULL",
            )
        if "uq_weekly_reviews_job_id" not in existing_uqs:
            batch_op.create_unique_constraint("uq_weekly_reviews_job_id", ["job_id"])
        if "answered_at" not in cols:
            batch_op.add_column(sa.Column("answered_at", sa.DateTime(), nullable=True))


def downgrade() -> None:
    with op.batch_alter_table("weekly_reviews") as batch_op:
        batch_op.drop_constraint("uq_weekly_reviews_job_id", type_="unique")
        batch_op.drop_column("answered_at")
        batch_op.drop_column("job_id")
