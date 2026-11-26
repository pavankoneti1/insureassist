"""Tests for the table definitions. No database is needed."""
from sqlalchemy import UniqueConstraint

from app.db.models import EMBEDDING_DIMENSIONS, Chunk, Document, DocumentStatus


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
