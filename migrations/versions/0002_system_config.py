"""Add persistent, audited system configuration.

Revision ID: 0002_system_config
Revises: 0001_initial
"""

from sqlalchemy import inspect

from alembic import op
import sqlalchemy as sa

revision = "0002_system_config"
down_revision = "0001_initial"
branch_labels = None
depends_on = None


def upgrade() -> None:
    # 0001 used metadata creation so a fresh installation may already contain
    # this table. The guard keeps upgrades safe for both old and fresh sites.
    if "system_config" in inspect(op.get_bind()).get_table_names():
        return
    op.create_table(
        "system_config",
        sa.Column("key", sa.String(length=128), nullable=False),
        sa.Column("value", sa.JSON(), nullable=False),
        sa.Column("updated_by", sa.Uuid(), nullable=True),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(["updated_by"], ["users.id"]),
        sa.PrimaryKeyConstraint("key"),
    )


def downgrade() -> None:
    raise RuntimeError("Downgrade is intentionally not supported for audited configuration")
