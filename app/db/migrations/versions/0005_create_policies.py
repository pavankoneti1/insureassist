"""Create the policies table, one row of extracted facts per document.

Revision ID: 0005
Revises: 0004
"""
import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects.postgresql import JSONB

revision: str = "0005"
down_revision: str | None = "0004"
branch_labels = None
depends_on = None


def upgrade() -> None:
    """Create the table, then queue extraction for documents that are already ready."""
    op.create_table(
        "policies",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("document_id", sa.Uuid(), nullable=False),
        sa.Column(
            "extraction_status",
            sa.Enum(
                "pending",
                "processing",
                "done",
                "failed",
                "waiting",
                name="extraction_status",
                native_enum=False,
                create_constraint=True,
                length=20,
            ),
            server_default="pending",
            nullable=False,
        ),
        sa.Column("attempts", sa.Integer(), server_default=sa.text("0"), nullable=False),
        sa.Column("retry_after", sa.DateTime(timezone=True), nullable=True),
        sa.Column("error_message", sa.Text(), nullable=True),
        sa.Column("policy_number", sa.String(200), nullable=True),
        sa.Column("insurer", sa.String(200), nullable=True),
        sa.Column("sum_insured", sa.String(200), nullable=True),
        sa.Column("waiting_periods", JSONB(), nullable=True),
        sa.Column("exclusions", JSONB(), nullable=True),
        sa.Column(
            "created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False
        ),
        sa.Column(
            "updated_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False
        ),
        sa.PrimaryKeyConstraint("id", name="pk_policies"),
        sa.ForeignKeyConstraint(
            ["document_id"],
            ["documents.id"],
            name="fk_policies_document_id_documents",
            ondelete="CASCADE",
        ),
        sa.UniqueConstraint("document_id", name="uq_policies_document_id"),
    )
    op.create_index(
        "ix_policies_extraction_status_retry_after",
        "policies",
        ["extraction_status", "retry_after"],
    )
    # Documents ingested before this migration get a pending row, so the sweep fills them
    # in. gen_random_uuid() is built into Postgres 13 and later.
    op.execute(
        "INSERT INTO policies (id, document_id) "
        "SELECT gen_random_uuid(), id FROM documents WHERE status = 'ready'"
    )


def downgrade() -> None:
    """Remove the table. The extracted facts can be extracted again."""
    op.drop_index("ix_policies_extraction_status_retry_after", table_name="policies")
    op.drop_table("policies")
