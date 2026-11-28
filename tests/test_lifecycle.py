"""Tests for claiming documents. The database is faked; the SQL itself is inspected."""
import asyncio
import uuid
from datetime import UTC, datetime
from unittest.mock import AsyncMock, MagicMock

import pytest
from sqlalchemy.dialects import postgresql

from app.db.models import Document, DocumentStatus
from app.ingestion import lifecycle


def fake_database(returned: str | None) -> AsyncMock:
    """A session whose UPDATE returns the given value."""
    database = AsyncMock()
    result = MagicMock()
    result.scalar_one_or_none.return_value = returned
    database.execute.return_value = result
    return database


def executed_sql(database: AsyncMock) -> tuple[str, dict]:
    """Return the Postgres SQL and parameters of the executed statement."""
    compiled = database.execute.await_args.args[0].compile(dialect=postgresql.dialect())
    return str(compiled), compiled.params


@pytest.mark.parametrize("file_hash", ["a" * 64, None])
def test_claim_returns_the_hash_only_when_a_row_changed(file_hash: str | None) -> None:
    """The hash comes back when the UPDATE matched, and the change is committed."""
    database = fake_database(file_hash)

    assert asyncio.run(lifecycle.claim_document(database, uuid.uuid4())) == file_hash
    database.commit.assert_awaited_once()


def test_record_page_count_saves_the_number() -> None:
    """Only the page count and update time change."""
    database = fake_database(None)

    asyncio.run(lifecycle.record_page_count(database, uuid.uuid4(), 35))

    sql, params = executed_sql(database)
    assert params["page_count"] == 35
    assert "status" not in sql
    database.commit.assert_awaited_once()


def test_mark_failed_saves_status_and_reason() -> None:
    """The user can read why it failed."""
    database = fake_database(None)

    asyncio.run(lifecycle.mark_failed(database, uuid.uuid4(), "No text found."))

    sql, params = executed_sql(database)
    assert params["status"] == DocumentStatus.FAILED
    assert params["error_message"] == "No text found."
    assert "WHERE documents.id" in sql
    database.commit.assert_awaited_once()


def test_claim_is_one_conditional_update() -> None:
    """The status check is part of the UPDATE itself."""
    database = fake_database(None)

    asyncio.run(lifecycle.claim_document(database, uuid.uuid4()))

    statement = database.execute.await_args.args[0]
    sql = str(statement.compile(dialect=postgresql.dialect()))
    assert sql.startswith("UPDATE documents SET status=")
    assert "documents.status IN" in sql
    assert "documents.updated_at < now() -" in sql
    assert "RETURNING documents.file_hash" in sql


def test_stale_boundary_is_not_yet_stale() -> None:
    """Exactly at the limit, the worker is still trusted."""
    now = datetime.now(UTC)
    document = Document(status=DocumentStatus.PROCESSING, updated_at=now - lifecycle.STALE_AFTER)

    assert lifecycle.needs_job(document, now) is False
