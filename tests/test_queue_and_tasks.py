"""Tests for publishing jobs, the worker settings and the task. Nothing contacts Redis."""
import asyncio
import logging
import uuid
from unittest.mock import AsyncMock, MagicMock

import pytest
from kombu.exceptions import OperationalError

from app.core.logging import JsonFormatter, request_id_var
from app.db import session
from app.ingestion import lifecycle, parser, queue, tasks, tokenizer
from worker.celery_app import celery_app, use_json_logging


def test_job_carries_only_ids(monkeypatch: pytest.MonkeyPatch) -> None:
    """The message holds the document ID and request ID, with limited retries."""
    send_task = MagicMock()
    monkeypatch.setattr(queue.celery_app, "send_task", send_task)
    document_id = uuid.uuid4()

    queue.enqueue_ingestion(document_id, "req-1")

    assert send_task.call_args.args == (queue.INGEST_TASK_NAME,)
    options = send_task.call_args.kwargs
    assert options["args"] == [str(document_id)]
    assert options["kwargs"] == {"request_id": "req-1"}
    assert options["retry_policy"]["max_retries"] == 2


def test_unreachable_broker_raises_a_clear_error(monkeypatch: pytest.MonkeyPatch) -> None:
    """Broker failures become QueueUnavailableError."""
    monkeypatch.setattr(
        queue.celery_app, "send_task", MagicMock(side_effect=OperationalError("refused"))
    )

    with pytest.raises(queue.QueueUnavailableError):
        queue.enqueue_ingestion(uuid.uuid4(), None)


def test_worker_settings_are_safe() -> None:
    """JSON only, late acknowledgement and one job reserved at a time."""
    assert celery_app.conf.accept_content == ["json"]
    assert celery_app.conf.task_acks_late is True
    assert celery_app.conf.worker_prefetch_multiplier == 1


def test_task_is_registered_under_the_published_name() -> None:
    """The worker knows the name the API sends."""
    assert tasks.ingest_document.name == queue.INGEST_TASK_NAME
    assert queue.INGEST_TASK_NAME in celery_app.tasks


def test_worker_logs_in_json() -> None:
    """The logging hook installs the JSON formatter."""
    root = logging.getLogger()
    previous_level = root.level

    use_json_logging()

    added = [h for h in root.handlers if isinstance(h.formatter, JsonFormatter)]
    assert len(added) == 1
    root.removeHandler(added[0])
    root.setLevel(previous_level)


def test_task_runs_with_the_request_id_and_resets_it(monkeypatch: pytest.MonkeyPatch) -> None:
    """Logs inside the task carry the upload's request ID."""
    seen: list[tuple[uuid.UUID, str | None]] = []

    async def fake_process(document_id: uuid.UUID) -> None:
        """Record what the task passed in."""
        seen.append((document_id, request_id_var.get()))

    monkeypatch.setattr(tasks, "process_document", fake_process)
    document_id = uuid.uuid4()

    tasks.ingest_document(str(document_id), request_id="req-9")

    assert seen == [(document_id, "req-9")]
    assert request_id_var.get() is None


@pytest.fixture
def lifecycle_calls(monkeypatch: pytest.MonkeyPatch) -> dict[str, AsyncMock]:
    """Replace every database change with a recorder."""
    calls = {
        name: AsyncMock() for name in ("claim_document", "record_page_count", "mark_failed")
    }
    calls["claim_document"].return_value = "a" * 64
    for name, fake in calls.items():
        monkeypatch.setattr(lifecycle, name, fake)
    return calls


def logged(caplog: pytest.LogCaptureFixture) -> list[str]:
    """The messages logged so far."""
    return [record.getMessage() for record in caplog.records]


@pytest.fixture(autouse=True)
def word_counter(monkeypatch: pytest.MonkeyPatch) -> None:
    """Count words, so tests do not need the downloaded vocabulary file."""
    monkeypatch.setattr(
        tokenizer, "load_token_counter", lambda _path: lambda text: len(text.split())
    )


def test_unclaimed_document_is_not_read(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    lifecycle_calls: dict[str, AsyncMock],
) -> None:
    """A duplicate job does nothing."""
    lifecycle_calls["claim_document"].return_value = None
    parse_pdf = MagicMock()
    monkeypatch.setattr(parser, "parse_pdf", parse_pdf)
    caplog.set_level(logging.INFO, logger="app.ingestion.tasks")

    asyncio.run(tasks.ingest(AsyncMock(), uuid.uuid4()))

    assert logged(caplog) == ["document skipped"]
    parse_pdf.assert_not_called()


def test_parsed_document_records_its_pages(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    lifecycle_calls: dict[str, AsyncMock],
) -> None:
    """The file is found by its hash and the page count is saved."""
    parse_pdf = MagicMock(return_value=[parser.Page(1, "text"), parser.Page(2, "")])
    monkeypatch.setattr(parser, "parse_pdf", parse_pdf)
    caplog.set_level(logging.INFO, logger="app.ingestion.tasks")
    document_id = uuid.uuid4()

    asyncio.run(tasks.ingest(AsyncMock(), document_id))

    assert parse_pdf.call_args.args[0].name == f"{'a' * 64}.pdf"
    assert lifecycle_calls["record_page_count"].await_args.args[1:] == (document_id, 2)
    lifecycle_calls["mark_failed"].assert_not_awaited()
    parsed, chunked = caplog.records[-2:]
    assert (parsed.pages, parsed.empty_pages, parsed.characters) == (2, 1, 4)
    assert (chunked.chunks, chunked.removed_lines) == (1, 0)


def test_unreadable_document_is_marked_failed(
    monkeypatch: pytest.MonkeyPatch, lifecycle_calls: dict[str, AsyncMock]
) -> None:
    """The reason is stored and no error escapes, so the job is not retried."""
    monkeypatch.setattr(
        parser, "parse_pdf", MagicMock(side_effect=parser.UnreadablePdfError("No text found."))
    )

    asyncio.run(tasks.ingest(AsyncMock(), uuid.uuid4()))

    assert lifecycle_calls["mark_failed"].await_args.args[2] == "No text found."
    lifecycle_calls["record_page_count"].assert_not_awaited()


def test_process_document_closes_the_engine(monkeypatch: pytest.MonkeyPatch) -> None:
    """Connections are released after the work."""
    close_engine, ingest = AsyncMock(), AsyncMock()
    monkeypatch.setattr(session, "get_engine", MagicMock())
    monkeypatch.setattr(session, "close_engine", close_engine)
    monkeypatch.setattr(tasks, "ingest", ingest)

    asyncio.run(tasks.process_document(uuid.uuid4()))

    ingest.assert_awaited_once()
    close_engine.assert_awaited_once()


def test_engine_is_closed_when_the_claim_fails(monkeypatch: pytest.MonkeyPatch) -> None:
    """A database error still releases connections, and the error is not hidden."""
    close_engine = AsyncMock()
    monkeypatch.setattr(session, "get_engine", MagicMock())
    monkeypatch.setattr(session, "close_engine", close_engine)
    monkeypatch.setattr(lifecycle, "claim_document", AsyncMock(side_effect=OSError("db down")))

    with pytest.raises(OSError):
        asyncio.run(tasks.process_document(uuid.uuid4()))

    close_engine.assert_awaited_once()
