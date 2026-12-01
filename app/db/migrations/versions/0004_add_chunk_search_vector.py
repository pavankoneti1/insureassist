"""Add a full-text search column and index, for exact words such as exclusion codes.

Revision ID: 0004
Revises: 0003
"""
import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects.postgresql import TSVECTOR

revision: str = "0004"
down_revision: str | None = "0003"
branch_labels = None
depends_on = None

# Frozen copy of the expression: a migration must keep doing what it did when written.
# The replacement joins "Excl 18" into "Excl18", because policies write it both ways.
SEARCH_VECTOR_SQL = (
    "to_tsvector('english', regexp_replace("
    "coalesce(section_heading, '') || ' ' || content, "
    "'excl\\s+([0-9])', 'Excl\\1', 'gi'))"
)


def upgrade() -> None:
    """Postgres fills the column for existing and future rows, then it is indexed."""
    op.add_column(
        "chunks",
        sa.Column(
            "search_vector",
            TSVECTOR(),
            sa.Computed(SEARCH_VECTOR_SQL, persisted=True),
            nullable=False,
        ),
    )
    op.create_index(
        "ix_chunks_search_vector", "chunks", ["search_vector"], postgresql_using="gin"
    )


def downgrade() -> None:
    """Remove the index and column."""
    op.drop_index("ix_chunks_search_vector", table_name="chunks")
    op.drop_column("chunks", "search_vector")
