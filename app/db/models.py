"""Database tables as Python classes. Change a table here AND add a migration."""
import uuid
from datetime import datetime
from enum import StrEnum

from pgvector.sqlalchemy import Vector
from sqlalchemy import (
    BigInteger,
    Computed,
    DateTime,
    Enum,
    ForeignKey,
    Index,
    MetaData,
    String,
    Text,
    UniqueConstraint,
    func,
    text,
)
from sqlalchemy.dialects.postgresql import JSONB, TSVECTOR
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship

# bge-small-en-v1.5 produces vectors of this length. A different model needs a migration.
EMBEDDING_DIMENSIONS = 384

# What keyword search looks through. "Excl 18" is indexed as "Excl18", because policies
# write codes both ways. Changing this needs a migration.
SEARCH_VECTOR_SQL = (
    "to_tsvector('english', regexp_replace("
    "coalesce(section_heading, '') || ' ' || content, "
    "'excl\\s+([0-9])', 'Excl\\1', 'gi'))"
)

# Predictable constraint names let later migrations refer to them.
NAMING_CONVENTION = {
    "pk": "pk_%(table_name)s",
    "fk": "fk_%(table_name)s_%(column_0_name)s_%(referred_table_name)s",
    "uq": "uq_%(table_name)s_%(column_0_N_name)s",
    "ck": "ck_%(table_name)s_%(constraint_name)s",
    "ix": "ix_%(table_name)s_%(column_0_N_name)s",
}


class Base(DeclarativeBase):
    """Parent of every table class."""

    metadata = MetaData(naming_convention=NAMING_CONVENTION)


class DocumentStatus(StrEnum):
    """Where a document is in the ingestion pipeline."""

    QUEUED = "queued"
    PROCESSING = "processing"
    READY = "ready"
    FAILED = "failed"


class ExtractionStatus(StrEnum):
    """Where a policy's summary is in the extraction process."""

    PENDING = "pending"
    PROCESSING = "processing"
    DONE = "done"
    FAILED = "failed"
    # The language models' daily limit was reached. Tried again once retry_after has passed.
    WAITING = "waiting"


class Document(Base):
    """One uploaded policy PDF."""

    __tablename__ = "documents"

    id: Mapped[uuid.UUID] = mapped_column(primary_key=True, default=uuid.uuid4)
    filename: Mapped[str] = mapped_column(String(255))
    # SHA-256 of the file. Unique, so the same PDF is never ingested twice.
    file_hash: Mapped[str] = mapped_column(String(64), unique=True)
    status: Mapped[DocumentStatus] = mapped_column(
        # Stored as text with a check constraint: easier to extend than a Postgres ENUM type.
        Enum(
            DocumentStatus,
            name="status",
            native_enum=False,
            create_constraint=True,
            length=20,
            values_callable=lambda statuses: [status.value for status in statuses],
        ),
        default=DocumentStatus.QUEUED,
    )
    page_count: Mapped[int | None]
    error_message: Mapped[str | None] = mapped_column(Text)
    # ID of the job working on the document, so that job's own retries may take it again.
    claimed_by: Mapped[str | None] = mapped_column(String(64))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), onupdate=func.now()
    )

    chunks: Mapped[list["Chunk"]] = relationship(
        back_populates="document", cascade="all, delete-orphan", passive_deletes=True
    )
    policy: Mapped["Policy | None"] = relationship(
        back_populates="document", cascade="all, delete-orphan", passive_deletes=True
    )


class Chunk(Base):
    """One searchable piece of a document."""

    __tablename__ = "chunks"
    __table_args__ = (
        # Also serves as the index for "all chunks of this document".
        UniqueConstraint("document_id", "chunk_index"),
        # HNSW: finds near vectors quickly by trading away a little accuracy.
        Index(
            "ix_chunks_embedding_hnsw",
            "embedding",
            postgresql_using="hnsw",
            postgresql_ops={"embedding": "vector_cosine_ops"},
        ),
        # GIN: finds the chunks containing a word without reading every chunk.
        Index("ix_chunks_search_vector", "search_vector", postgresql_using="gin"),
    )

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True)
    document_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("documents.id", ondelete="CASCADE"))
    # Position of the chunk within its document, starting at 0.
    chunk_index: Mapped[int]
    # Pages and heading are what a citation shows to the user.
    # The first page, and the last page: a clause may continue onto the next one.
    page_number: Mapped[int]
    page_end: Mapped[int]
    section_heading: Mapped[str | None] = mapped_column(String(500))
    content: Mapped[str] = mapped_column(Text)
    char_start: Mapped[int]
    char_end: Mapped[int]
    embedding: Mapped[list[float]] = mapped_column(Vector(EMBEDDING_DIMENSIONS))
    # Filled by Postgres; deferred because the application never needs to load it.
    search_vector: Mapped[str] = mapped_column(
        TSVECTOR, Computed(SEARCH_VECTOR_SQL, persisted=True), deferred=True
    )

    document: Mapped[Document] = relationship(back_populates="chunks")


class Policy(Base):
    """The key facts of one document, extracted by a language model.

    The row exists as soon as the document is ready, so a summary that is still waiting
    for the model is visible and can be retried. The fact columns stay empty until done.
    """

    __tablename__ = "policies"
    __table_args__ = (
        # The background sweep looks for rows to retry by status and time.
        Index("ix_policies_extraction_status_retry_after", "extraction_status", "retry_after"),
    )

    id: Mapped[uuid.UUID] = mapped_column(primary_key=True, default=uuid.uuid4)
    # Unique: one summary per document. Deleting the document deletes its summary.
    document_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("documents.id", ondelete="CASCADE"), unique=True
    )
    extraction_status: Mapped[ExtractionStatus] = mapped_column(
        Enum(
            ExtractionStatus,
            name="extraction_status",
            native_enum=False,
            create_constraint=True,
            length=20,
            values_callable=lambda statuses: [status.value for status in statuses],
        ),
        default=ExtractionStatus.PENDING,
        # The migration also creates rows for existing documents, in plain SQL.
        server_default=ExtractionStatus.PENDING.value,
    )
    # Tries so far. Wrong or unreadable model output counts; a reached daily limit does not.
    attempts: Mapped[int] = mapped_column(default=0, server_default=text("0"))
    # Earliest time the sweep may try again, for rows in the "waiting" status.
    retry_after: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    error_message: Mapped[str | None] = mapped_column(Text)
    policy_number: Mapped[str | None] = mapped_column(String(200))
    insurer: Mapped[str | None] = mapped_column(String(200))
    sum_insured: Mapped[str | None] = mapped_column(String(200))
    # Lists of WaitingPeriod and Exclusion (app/ingestion/schemas.py). Always read whole,
    # never filtered in SQL, so JSON is simpler than a table each. NULL until extracted.
    waiting_periods: Mapped[list[dict] | None] = mapped_column(JSONB)
    exclusions: Mapped[list[dict] | None] = mapped_column(JSONB)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), onupdate=func.now()
    )

    document: Mapped[Document] = relationship(back_populates="policy")
