"""Deduplicate consents and add unique constraint on (user_id, type)

Revision ID: 0002_unique_consent
Revises: 0001_phase2_core
Create Date: 2026-12-19
"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa

revision: str = "0002_unique_consent"
down_revision: Union[str, Sequence[str], None] = "0001_phase2_core"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    bind = op.get_bind()
    inspector = sa.inspect(bind)
    if "consents" not in set(inspector.get_table_names()):
        return

    # Keep only the latest row (highest id) per (user_id, type)
    bind.execute(
        sa.text(
            """
            DELETE FROM consents
            WHERE id NOT IN (
                SELECT MAX(id)
                FROM consents
                GROUP BY user_id, type
            )
            """
        )
    )

    existing_uqs = {uq["name"] for uq in inspector.get_unique_constraints("consents")}
    if "uq_consents_user_type" not in existing_uqs:
        with op.batch_alter_table("consents") as batch_op:
            batch_op.create_unique_constraint("uq_consents_user_type", ["user_id", "type"])


def downgrade() -> None:
    with op.batch_alter_table("consents") as batch_op:
        batch_op.drop_constraint("uq_consents_user_type", type_="unique")
