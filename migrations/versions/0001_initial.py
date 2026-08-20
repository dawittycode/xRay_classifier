"""Initial Spine Triage AI schema."""

from alembic import op

revision = "0001_initial"
down_revision = None
branch_labels = None
depends_on = None


def upgrade() -> None:
    # Runtime metadata creation is also supported for the functional SQLite path.
    from spine_ai.db.session import init_db

    init_db()


def downgrade() -> None:
    raise RuntimeError("Downgrade is intentionally not supported for clinical audit data")
