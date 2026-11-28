"""Tests for claiming documents. The database is faked; the SQL itself is inspected."""
import asyncio
import uuid
from datetime import UTC, datetime
from unittest.mock import AsyncMock, MagicMock

import pytest
from sqlalchemy.dialects import postgresql

from app.db.models import Document, DocumentStatus
from app.ingestion import lifecycle


def fake_database(claimed_id: uuid.UUID | None) -> AsyncMock:
    """A session whose UPDATE returns the given ID."""
    database = AsyncMock()
    result = MagicMock()
    result.scalar_one_or_none.return_value = claimed_id
    database.execute.return_value = result
    return database


@pytest.mark.parametrize(("claimed_id", "expected"), [(uuid.uuid4(), True), (None, False)])
def test_claim_reports_whether_a_row_changed(claimed_id: uuid.UUID | None, expected: bool) -> None:
    """True only when the UPDATE matched, and the change is committed."""
    database = fake_database(claimed_id)

    assert asyncio.run(lifecycle.claim_document(database, uuid.uuid4())) is expected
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
    assert "RETURNING documents.id" in sql


def test_stale_boundary_is_not_yet_stale() -> None:
    """Exactly at the limit, the worker is still trusted."""
    now = datetime.now(UTC)
    document = Document(status=DocumentStatus.PROCESSING, updated_at=now - lifecycle.STALE_AFTER)

    assert lifecycle.needs_job(document, now) is False
