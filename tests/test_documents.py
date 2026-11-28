"""Tests for the document endpoints. The database is faked."""
import asyncio
import uuid
from datetime import UTC, datetime
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import pytest
from fastapi.testclient import TestClient
from sqlalchemy.exc import IntegrityError

from app.core.config import Settings, get_settings
from app.db import session
from app.db.models import Document, DocumentStatus
from app.main import create_app

PDF = b"%PDF-1.7\nsample policy"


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
