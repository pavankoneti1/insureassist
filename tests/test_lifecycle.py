"""Tests for status changes. The database is faked; the SQL itself is inspected."""
import asyncio
import uuid
from datetime import UTC, datetime
from unittest.mock import AsyncMock, MagicMock

import pytest
from sqlalchemy.dialects import postgresql

from app.db.models import Document, DocumentStatus
from app.ingestion import chunker, lifecycle


def fake_database(returned: str | None = None) -> AsyncMock:
    """A session whose UPDATE returns the given value."""
    database = AsyncMock()
    result = MagicMock()
    result.scalar_one_or_none.return_value = returned
    database.execute.return_value = result
    return database


def compile_statement(statement: object) -> tuple[str, dict]:
    """Return Postgres SQL and parameters."""
    compiled = statement.compile(dialect=postgresql.dialect())
    return str(compiled), compiled.params


def executed_sql(database: AsyncMock) -> tuple[str, dict]:
    """The last executed statement."""
    return compile_statement(database.execute.await_args.args[0])


def make_chunk(index: int) -> chunker.Chunk:
    """A small chunk."""
    return chunker.Chunk(index, 2, 3, "SECTION A", f"text {index}", 0, 6)


@pytest.mark.parametrize("file_hash", ["a" * 64, None])
def test_claim_returns_the_hash_only_when_a_row_changed(file_hash: str | None) -> None:
    """The hash comes back when the UPDATE matched, and the change is committed."""
    database = fake_database(file_hash)

    assert asyncio.run(lifecycle.claim_document(database, uuid.uuid4(), "job-1")) == file_hash
    database.commit.assert_awaited_once()


def test_claim_is_one_conditional_update_that_records_the_job() -> None:
    """Waiting, stale or this job's own documents can be claimed."""
    database = fake_database()

    asyncio.run(lifecycle.claim_document(database, uuid.uuid4(), "job-1"))

    sql, params = executed_sql(database)
    assert sql.startswith("UPDATE documents SET status=")
    assert "documents.status IN" in sql
    assert "documents.updated_at < now() -" in sql
    assert "documents.claimed_by = " in sql
    assert "RETURNING documents.file_hash" in sql
    assert params["claimed_by"] == "job-1"
    assert "job-1" in [value for key, value in params.items() if key != "claimed_by"]


def test_record_page_count_saves_the_number() -> None:
    """Only the page count and update time change."""
    database = fake_database()

    asyncio.run(lifecycle.record_page_count(database, uuid.uuid4(), 35))

    sql, params = executed_sql(database)
    assert params["page_count"] == 35
    assert "status" not in sql
    database.commit.assert_awaited_once()


def test_mark_failed_saves_status_and_reason() -> None:
    """The user can read why it failed."""
    database = fake_database()

    asyncio.run(lifecycle.mark_failed(database, uuid.uuid4(), "No text found."))

    sql, params = executed_sql(database)
    assert params["status"] == DocumentStatus.FAILED
    assert params["error_message"] == "No text found."
    assert "WHERE documents.id" in sql
    database.commit.assert_awaited_once()


def test_giving_up_never_overrides_a_ready_or_foreign_document() -> None:
    """The failure applies only to this job's unfinished document."""
    database = fake_database()

    asyncio.run(lifecycle.mark_gave_up(database, uuid.uuid4(), "job-1", "Failed."))

    sql, params = executed_sql(database)
    assert "documents.status != " in sql
    assert "documents.claimed_by IS NULL OR documents.claimed_by = " in sql
    assert DocumentStatus.READY in params.values()
    database.commit.assert_awaited_once()


def test_chunks_are_replaced_and_document_readied_in_one_commit() -> None:
    """Delete, one bulk insert and the status change share a transaction."""
    database = fake_database()
    document_id = uuid.uuid4()

    asyncio.run(
        lifecycle.save_chunks(
            database, document_id, [make_chunk(0), make_chunk(1)], [[0.1], [0.2]]
        )
    )

    calls = database.execute.await_args_list
    statements = [compile_statement(call.args[0])[0] for call in calls]
    assert [sql.split()[0] for sql in statements] == ["DELETE", "INSERT", "UPDATE"]
    rows = calls[1].args[1]
    assert [row["chunk_index"] for row in rows] == [0, 1]
    assert (rows[1]["page_number"], rows[1]["page_end"], rows[1]["embedding"]) == (2, 3, [0.2])
    assert rows[0]["document_id"] == document_id
    assert executed_sql(database)[1]["status"] == DocumentStatus.READY
    database.commit.assert_awaited_once()


def test_nothing_is_committed_when_saving_fails() -> None:
    """A failed insert leaves the transaction uncommitted."""
    database = fake_database()
    database.execute.side_effect = [MagicMock(), OSError("connection lost")]

    with pytest.raises(OSError):
        asyncio.run(lifecycle.save_chunks(database, uuid.uuid4(), [make_chunk(0)], [[0.1]]))

    database.commit.assert_not_awaited()


def test_each_chunk_needs_exactly_one_vector() -> None:
    """A mismatch is an error before anything is deleted."""
    database = fake_database()

    with pytest.raises(ValueError):
        asyncio.run(lifecycle.save_chunks(database, uuid.uuid4(), [make_chunk(0)], []))

    database.execute.assert_not_awaited()


def test_stale_boundary_is_not_yet_stale() -> None:
    """Exactly at the limit, the worker is still trusted."""
    now = datetime.now(UTC)
    document = Document(status=DocumentStatus.PROCESSING, updated_at=now - lifecycle.STALE_AFTER)

    assert lifecycle.needs_job(document, now) is False
