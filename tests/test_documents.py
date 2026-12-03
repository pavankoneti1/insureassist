"""Tests for the document endpoints. The database is faked."""
import asyncio
import uuid
from datetime import UTC, datetime, timedelta
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import pytest
from fastapi.testclient import TestClient
from sqlalchemy.exc import IntegrityError

from app.core.config import Settings, get_settings
from app.core.logging import REQUEST_ID_HEADER
from app.db import session
from app.db.models import Document, DocumentStatus, ExtractionStatus, Policy
from app.ingestion import queue
from app.main import create_app

PDF = b"%PDF-1.7\nsample policy"


@pytest.fixture(autouse=True)
def enqueue(monkeypatch: pytest.MonkeyPatch) -> MagicMock:
    """Record queued jobs instead of contacting Redis."""
    fake = MagicMock()
    monkeypatch.setattr(queue, "enqueue_ingestion", fake)
    return fake


def existing_document(**changes: object) -> Document:
    """A document as it would be loaded from the database."""
    values = {
        "id": uuid.uuid4(),
        "filename": "first-upload.pdf",
        "file_hash": "a" * 64,
        "status": DocumentStatus.READY,
        "page_count": 12,
        "error_message": None,
        "created_at": datetime.now(UTC),
    }
    return Document(**(values | changes))


def fake_database(found: list[Document | None]) -> MagicMock:
    """A session that returns the given lookups and fills defaults on commit."""
    database = MagicMock()
    database.scalar = AsyncMock(side_effect=found)
    database.get = AsyncMock(return_value=None)
    database.rollback = AsyncMock()

    async def commit() -> None:
        """Do what the real insert would: set the ID, status and creation time."""
        document = database.add.call_args.args[0]
        document.id = uuid.uuid4()
        document.status = DocumentStatus.QUEUED
        document.created_at = datetime.now(UTC)

    database.commit = AsyncMock(side_effect=commit)
    return database


def client_for(database: MagicMock, upload_dir: Path, max_upload_mb: int = 1) -> TestClient:
    """Build the app with the fake database and a temporary upload folder."""
    application = create_app()
    application.dependency_overrides[session.get_session] = lambda: database
    application.dependency_overrides[get_settings] = lambda: Settings(
        _env_file=None, upload_dir=upload_dir, max_upload_mb=max_upload_mb
    )
    return TestClient(application)


def upload(client: TestClient, content: bytes = PDF, name: str = "policy.pdf") -> object:
    """Send one file to POST /documents."""
    return client.post("/documents", files={"file": (name, content, "application/pdf")})


def test_new_pdf_is_accepted_as_queued(tmp_path: Path) -> None:
    """A new file returns 202, a document ID and status queued."""
    database = fake_database(found=[None])

    response = upload(client_for(database, tmp_path), name="../my policy.pdf")

    assert response.status_code == 202
    body = response.json()
    assert uuid.UUID(body["document_id"])
    assert (body["filename"], body["status"]) == ("my policy.pdf", "queued")
    assert "file_hash" not in body
    assert len(list(tmp_path.glob("*.pdf"))) == 1
    database.commit.assert_awaited_once()


def test_duplicate_returns_the_existing_document(tmp_path: Path) -> None:
    """Uploading known content returns 200 and creates nothing."""
    original = existing_document()
    database = fake_database(found=[original])

    response = upload(client_for(database, tmp_path))

    assert response.status_code == 200
    assert response.json()["document_id"] == str(original.id)
    database.add.assert_not_called()


def test_simultaneous_duplicate_upload_is_handled(tmp_path: Path) -> None:
    """If the unique constraint fires, the winner's document is returned."""
    winner = existing_document(status=DocumentStatus.QUEUED)
    database = fake_database(found=[None, winner])
    database.commit = AsyncMock(side_effect=IntegrityError("insert", {}, Exception()))

    response = upload(client_for(database, tmp_path))

    assert response.status_code == 200
    assert response.json()["document_id"] == str(winner.id)
    database.rollback.assert_awaited_once()


def test_other_integrity_errors_are_not_hidden(tmp_path: Path) -> None:
    """A constraint failure with no duplicate is a real error."""
    database = fake_database(found=[None, None])
    database.commit = AsyncMock(side_effect=IntegrityError("insert", {}, Exception()))

    response = upload(client_for(database, tmp_path))

    assert response.status_code == 500
    assert response.json()["detail"] == "Internal server error"


def test_new_document_is_queued_with_the_request_id(tmp_path: Path, enqueue: MagicMock) -> None:
    """The job carries the document ID and the upload's request ID."""
    database = fake_database(found=[None])

    response = upload(client_for(database, tmp_path))

    document_id, request_id = enqueue.call_args.args
    assert str(document_id) == response.json()["document_id"]
    assert request_id == response.headers[REQUEST_ID_HEADER]


@pytest.mark.parametrize(
    ("document_status", "unchanged_for", "should_queue"),
    [
        (DocumentStatus.QUEUED, timedelta(0), True),
        (DocumentStatus.FAILED, timedelta(0), True),
        (DocumentStatus.PROCESSING, timedelta(minutes=1), False),
        (DocumentStatus.PROCESSING, timedelta(hours=1), True),
        (DocumentStatus.READY, timedelta(hours=1), False),
    ],
)
def test_reupload_queues_only_unfinished_documents(
    tmp_path: Path,
    enqueue: MagicMock,
    document_status: DocumentStatus,
    unchanged_for: timedelta,
    should_queue: bool,
) -> None:
    """Uploading again retries lost work without duplicating live or finished work."""
    original = existing_document(
        status=document_status, updated_at=datetime.now(UTC) - unchanged_for
    )

    response = upload(client_for(fake_database(found=[original]), tmp_path))

    assert response.status_code == 200
    assert enqueue.called is should_queue


def test_queue_outage_returns_503_and_keeps_the_document(
    tmp_path: Path, enqueue: MagicMock
) -> None:
    """The row and file stay, so uploading again can retry."""
    enqueue.side_effect = queue.QueueUnavailableError("down")
    database = fake_database(found=[None])

    response = upload(client_for(database, tmp_path))

    assert response.status_code == 503
    assert "Upload it again" in response.json()["detail"]
    database.commit.assert_awaited_once()
    assert len(list(tmp_path.glob("*.pdf"))) == 1


def test_rejected_upload_queues_nothing(tmp_path: Path, enqueue: MagicMock) -> None:
    """No job is sent for an invalid file."""
    upload(client_for(fake_database(found=[]), tmp_path), content=b"plain text")

    enqueue.assert_not_called()


def test_non_pdf_is_rejected(tmp_path: Path) -> None:
    """The contents decide, not the name or content type."""
    database = fake_database(found=[])

    response = upload(client_for(database, tmp_path), content=b"plain text")

    assert response.status_code == 415
    database.add.assert_not_called()


def test_too_large_file_is_rejected(tmp_path: Path) -> None:
    """Files over the limit get 413."""
    database = fake_database(found=[])
    content = b"%PDF-" + b"x" * (1024 * 1024)

    response = upload(client_for(database, tmp_path), content=content)

    assert response.status_code == 413
    assert "1 MB" in response.json()["detail"]
    assert list(tmp_path.iterdir()) == []


def test_missing_file_is_rejected(tmp_path: Path) -> None:
    """The file field is required."""
    assert client_for(fake_database([]), tmp_path).post("/documents").status_code == 422


def test_status_of_a_known_document(tmp_path: Path) -> None:
    """GET returns the stored status."""
    document = existing_document()
    database = fake_database(found=[])
    database.get = AsyncMock(return_value=document)

    response = client_for(database, tmp_path).get(f"/documents/{document.id}")

    assert response.status_code == 200
    assert (response.json()["status"], response.json()["page_count"]) == ("ready", 12)


@pytest.mark.parametrize(("document_id", "expected"), [(str(uuid.uuid4()), 404), ("abc", 422)])
def test_unknown_or_malformed_id(tmp_path: Path, document_id: str, expected: int) -> None:
    """Unknown IDs are 404 and malformed IDs are 422."""
    client = client_for(fake_database([]), tmp_path)

    assert client.get(f"/documents/{document_id}").status_code == expected


def listing_database(documents: list[Document]) -> MagicMock:
    """A session whose list query returns the documents."""
    database = MagicMock()
    result = MagicMock()
    result.all.return_value = documents
    database.scalars = AsyncMock(return_value=result)
    return database


def test_documents_are_listed_newest_first_and_paginated(tmp_path: Path) -> None:
    """The query is ordered and bounded."""
    document = existing_document()
    database = listing_database([document])

    response = client_for(database, tmp_path).get("/documents?limit=5&offset=10")

    assert response.status_code == 200
    assert response.json()[0]["document_id"] == str(document.id)
    assert "file_hash" not in response.json()[0]
    compiled = database.scalars.await_args.args[0].compile()
    assert "ORDER BY documents.created_at DESC" in str(compiled)
    assert {5, 10} <= set(compiled.params.values())


@pytest.mark.parametrize("query", ["limit=0", "limit=101", "offset=-1"])
def test_unreasonable_pages_are_rejected(tmp_path: Path, query: str) -> None:
    """The page size has a maximum."""
    client = client_for(listing_database([]), tmp_path)

    assert client.get(f"/documents?{query}").status_code == 422


def test_get_session_yields_a_session_bound_to_the_engine(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Each request gets a session that keeps objects readable after commit."""
    engine = MagicMock()
    monkeypatch.setattr(session, "get_engine", lambda: engine)

    async def first_session() -> object:
        """Take one session from the dependency and close it."""
        generator = session.get_session()
        database = await anext(generator)
        await generator.aclose()
        return database

    database = asyncio.run(first_session())

    assert database.bind is engine
    assert database.sync_session.expire_on_commit is False


def summary_client(tmp_path: Path, policy: Policy | None, document: Document | None) -> TestClient:
    """A client whose database holds the given policy row and document."""
    database = fake_database(found=[policy])
    database.get = AsyncMock(return_value=document)
    return client_for(database, tmp_path)


def test_a_finished_summary_shows_its_facts(tmp_path: Path) -> None:
    """Facts and the pages to cite come back, and the retry bookkeeping stays hidden."""
    policy = Policy(
        extraction_status=ExtractionStatus.DONE,
        attempts=2,
        policy_number="P/123",
        insurer="Bajaj",
        sum_insured="Rs. 5,00,000",
        waiting_periods=[{"condition": "Asthma", "months": 24, "page": 3}],
        exclusions=[{"code": "Excl 18", "title": "Cosmetic surgery", "description": "", "page": 4}],
    )

    response = summary_client(tmp_path, policy, None).get(f"/documents/{uuid.uuid4()}/summary")

    assert response.status_code == 200
    body = response.json()
    assert body["extraction_status"] == "done"
    assert body["insurer"] == "Bajaj"
    assert body["waiting_periods"] == [{"condition": "Asthma", "months": 24, "page": 3}]
    assert body["exclusions"][0]["code"] == "Excl 18"
    assert "attempts" not in body
    assert "id" not in body


def test_a_waiting_summary_says_why_and_when(tmp_path: Path) -> None:
    """The screen can tell the user the daily limit was reached and when it will retry."""
    retry_after = datetime.now(UTC) + timedelta(hours=1)
    policy = Policy(
        extraction_status=ExtractionStatus.WAITING,
        retry_after=retry_after,
        error_message="The language models' daily limit was reached.",
    )

    response = summary_client(tmp_path, policy, None).get(f"/documents/{uuid.uuid4()}/summary")

    body = response.json()
    assert body["extraction_status"] == "waiting"
    assert body["error_message"].startswith("The language models")
    assert body["retry_after"] is not None
    assert body["insurer"] is None
    assert body["exclusions"] is None


def test_a_document_without_a_summary_row_is_pending(tmp_path: Path) -> None:
    """The document exists but the worker has not noticed it yet."""
    response = summary_client(tmp_path, None, existing_document()).get(
        f"/documents/{uuid.uuid4()}/summary"
    )

    assert response.status_code == 200
    assert response.json()["extraction_status"] == "pending"


def test_summary_of_an_unknown_document_is_404(tmp_path: Path) -> None:
    """Neither a summary row nor a document."""
    response = summary_client(tmp_path, None, None).get(f"/documents/{uuid.uuid4()}/summary")

    assert response.status_code == 404


def test_summary_of_a_malformed_id_is_rejected(tmp_path: Path) -> None:
    """The ID is validated before any query."""
    assert summary_client(tmp_path, None, None).get("/documents/nope/summary").status_code == 422
