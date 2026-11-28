"""Tests for publishing jobs, the worker settings and the task. Nothing contacts Redis."""
import asyncio
import json
import logging
import uuid
from unittest.mock import AsyncMock, MagicMock

import pytest
from kombu.exceptions import OperationalError

from app.core.logging import JsonFormatter, request_id_var
from app.db import session
from app.ingestion import lifecycle, queue, tasks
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


@pytest.mark.parametrize(
    ("claimed", "message"), [(True, "document claimed"), (False, "document skipped")]
)
def test_process_document_logs_the_claim_result(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    claimed: bool,
    message: str,
) -> None:
    """The outcome is logged and the engine is closed."""
    close_engine = AsyncMock()
    monkeypatch.setattr(session, "get_engine", MagicMock())
    monkeypatch.setattr(session, "close_engine", close_engine)
    monkeypatch.setattr(lifecycle, "claim_document", AsyncMock(return_value=claimed))
    caplog.set_level(logging.INFO, logger="app.ingestion.tasks")

    asyncio.run(tasks.process_document(uuid.uuid4()))

    assert message in json.dumps([record.getMessage() for record in caplog.records])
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
