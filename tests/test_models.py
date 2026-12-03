"""Tests for the table definitions. No database is needed."""
from sqlalchemy import UniqueConstraint

from app.db.models import (
    EMBEDDING_DIMENSIONS,
    Chunk,
    Document,
    DocumentStatus,
    ExtractionStatus,
    Policy,
)


def test_new_documents_start_as_queued() -> None:
    """The status column defaults to queued."""
    assert Document.__table__.c.status.default.arg is DocumentStatus.QUEUED


def test_statuses_are_stored_as_lowercase_words() -> None:
    """The database stores "queued", not "QUEUED"."""
    assert Document.__table__.c.status.type.enums == ["queued", "processing", "ready", "failed"]


def test_file_hash_is_unique() -> None:
    """The same file cannot be stored twice."""
    assert Document.__table__.c.file_hash.unique is True


def test_embedding_has_the_model_dimensions() -> None:
    """The vector column matches bge-small."""
    assert EMBEDDING_DIMENSIONS == 384
    assert Chunk.__table__.c.embedding.type.dim == EMBEDDING_DIMENSIONS


def test_embedding_has_a_cosine_hnsw_index() -> None:
    """Similarity search is indexed."""
    index = next(i for i in Chunk.__table__.indexes if i.name == "ix_chunks_embedding_hnsw")

    assert index.dialect_options["postgresql"]["using"] == "hnsw"
    assert index.dialect_options["postgresql"]["ops"] == {"embedding": "vector_cosine_ops"}


def test_chunk_position_is_unique_within_a_document() -> None:
    """A retried ingestion cannot insert the same chunk twice."""
    unique_columns = [
        [column.name for column in constraint.columns]
        for constraint in Chunk.__table__.constraints
        if isinstance(constraint, UniqueConstraint)
    ]

    assert ["document_id", "chunk_index"] in unique_columns


def test_deleting_a_document_deletes_its_chunks() -> None:
    """The foreign key cascades, so no orphan chunks remain."""
    foreign_key = next(iter(Chunk.__table__.c.document_id.foreign_keys))

    assert foreign_key.ondelete == "CASCADE"
    assert "delete-orphan" in Document.chunks.property.cascade


def test_policy_summary_starts_as_pending_with_no_tries() -> None:
    """A new summary waits for extraction, with a clean count in Python and in SQL."""
    columns = Policy.__table__.c

    assert columns.extraction_status.default.arg is ExtractionStatus.PENDING
    assert columns.extraction_status.server_default.arg == "pending"
    assert str(columns.attempts.server_default.arg) == "0"


def test_extraction_statuses_are_stored_as_lowercase_words() -> None:
    """The "waiting" status is how a reached daily limit is remembered."""
    assert Policy.__table__.c.extraction_status.type.enums == [
        "pending",
        "processing",
        "done",
        "failed",
        "waiting",
    ]


def test_each_document_has_at_most_one_policy_summary() -> None:
    """Two workers cannot both create the summary row of one document."""
    assert Policy.__table__.c.document_id.unique is True


def test_deleting_a_document_deletes_its_policy_summary() -> None:
    """No summary outlives its document."""
    foreign_key = next(iter(Policy.__table__.c.document_id.foreign_keys))

    assert foreign_key.ondelete == "CASCADE"
    assert "delete-orphan" in Document.policy.property.cascade


def test_the_sweep_has_an_index_on_status_and_time() -> None:
    """Finding rows that are due for a retry does not read the whole table."""
    index = next(i for i in Policy.__table__.indexes if i.name.startswith("ix_policies_"))

    assert [column.name for column in index.columns] == ["extraction_status", "retry_after"]


def test_facts_stay_empty_until_extracted() -> None:
    """Only the bookkeeping columns are required."""
    columns = Policy.__table__.c

    for name in ("policy_number", "insurer", "sum_insured", "waiting_periods", "exclusions"):
        assert columns[name].nullable is True
