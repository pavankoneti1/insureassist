"""Record which job holds a document, so its retries can continue the work.

Revision ID: 0003
Revises: 0002
"""
import sqlalchemy as sa
from alembic import op

revision: str = "0003"
down_revision: str | None = "0002"
branch_labels = None
depends_on = None


def upgrade() -> None:
    """Add the optional column."""
    op.add_column("documents", sa.Column("claimed_by", sa.String(64), nullable=True))


def downgrade() -> None:
    """Remove the column."""
    op.drop_column("documents", "claimed_by")
