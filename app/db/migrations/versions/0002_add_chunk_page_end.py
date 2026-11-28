"""Add the last page of a chunk, so citations can cover a clause that crosses pages.

Revision ID: 0002
Revises: 0001
"""
import sqlalchemy as sa
from alembic import op

revision: str = "0002"
down_revision: str | None = "0001"
branch_labels = None
depends_on = None


def upgrade() -> None:
    """Add the column, fill existing rows, then require a value."""
    # Added as nullable first: a required column cannot be added to a table that has rows.
    op.add_column("chunks", sa.Column("page_end", sa.Integer(), nullable=True))
    op.execute("UPDATE chunks SET page_end = page_number")
    op.alter_column("chunks", "page_end", nullable=False)


def downgrade() -> None:
    """Remove the column."""
    op.drop_column("chunks", "page_end")
