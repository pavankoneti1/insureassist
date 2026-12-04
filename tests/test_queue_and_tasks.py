"""Tests for publishing jobs, the worker settings and the task.

Redis, Postgres and the embedding model are faked.
"""
import asyncio
import logging
import uuid
from unittest.mock import AsyncMock, MagicMock

import pytest
from celery.exceptions import Retry
from kombu.exceptions import OperationalError

from app.core.config import Settings
from app.core.logging import JsonFormatter, request_id_var
from app.db import session
from app.ingestion import lifecycle, parser, queue, summaries, tasks, tokenizer
from app.rag import embeddings
from worker.celery_app import celery_app, use_json_logging

# The autouse fixture below replaces this; the tests of the function itself put it back.
REAL_ENQUEUE_SUMMARY_SWEEP = queue.enqueue_summary_sweep


@pytest.fixture(autouse=True)
def fake_model(monkeypatch: pytest.MonkeyPatch) -> MagicMock:
    """Count words as tokens and return tiny vectors, so no model files are needed."""
    monkeypatch.setattr(
        tokenizer, "load_token_counter", lambda _path: lambda text: len(text.split())
    )
    embed = MagicMock(side_effect=lambda texts, _model_dir: [[0.0]] * len(texts))
    monkeypatch.setattr(embeddings, "embed_passages", embed)
    return embed


@pytest.fixture(autouse=True)
def sweep_request(monkeypatch: pytest.MonkeyPatch) -> MagicMock:
    """Record requests for a summary sweep instead of contacting Redis."""
    fake = MagicMock()
    monkeypatch.setattr(queue, "enqueue_summary_sweep", fake)
    return fake


@pytest.fixture
def lifecycle_calls(monkeypatch: pytest.MonkeyPatch) -> dict[str, AsyncMock]:
    """Replace every database change with a recorder."""
    names = ("claim_document", "record_page_count", "mark_failed", "mark_gave_up", "save_chunks")
    calls = {name: AsyncMock() for name in names}
    calls["claim_document"].return_value = "a" * 64
    for name, fake in calls.items():
        monkeypatch.setattr(lifecycle, name, fake)
    return calls


def run_ingest(document_id: uuid.UUID | None = None) -> None:
    """Run one ingestion with a fake session."""
    asyncio.run(tasks.ingest(AsyncMock(), document_id or uuid.uuid4(), "job-1"))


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


def test_unclaimed_document_is_not_read(
    monkeypatch: pytest.MonkeyPatch, lifecycle_calls: dict[str, AsyncMock]
) -> None:
    """A duplicate job does nothing."""
    lifecycle_calls["claim_document"].return_value = None
    parse_pdf = MagicMock()
    monkeypatch.setattr(parser, "parse_pdf", parse_pdf)

    run_ingest()

    parse_pdf.assert_not_called()
    lifecycle_calls["save_chunks"].assert_not_awaited()


def test_document_is_chunked_embedded_and_saved(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    lifecycle_calls: dict[str, AsyncMock],
    fake_model: MagicMock,
) -> None:
    """The file is found by its hash; each chunk gets a vector and is saved."""
    parse_pdf = MagicMock(return_value=[parser.Page(1, "SECTION A\ntext"), parser.Page(2, "")])
    monkeypatch.setattr(parser, "parse_pdf", parse_pdf)
    caplog.set_level(logging.INFO, logger="app.ingestion.tasks")
    document_id = uuid.uuid4()

    run_ingest(document_id)

    assert lifecycle_calls["claim_document"].await_args.args[1:] == (document_id, "job-1")
    assert parse_pdf.call_args.args[0].name == f"{'a' * 64}.pdf"
    assert lifecycle_calls["record_page_count"].await_args.args[1:] == (document_id, 2)
    assert fake_model.call_args.args[0] == ["SECTION A\nSECTION A\ntext"]
    saved_id, chunks, vectors = lifecycle_calls["save_chunks"].await_args.args[1:]
    assert (saved_id, len(chunks), vectors) == (document_id, 1, [[0.0]])
    assert caplog.records[-1].getMessage() == "document ready"


def test_unreadable_document_is_marked_failed(
    monkeypatch: pytest.MonkeyPatch, lifecycle_calls: dict[str, AsyncMock]
) -> None:
    """The reason is stored and no error escapes, so the job is not retried."""
    monkeypatch.setattr(
        parser, "parse_pdf", MagicMock(side_effect=parser.UnreadablePdfError("No text found."))
    )

    run_ingest()

    assert lifecycle_calls["mark_failed"].await_args.args[2] == "No text found."
    lifecycle_calls["save_chunks"].assert_not_awaited()


def test_document_without_chunks_is_failed_not_ready(
    monkeypatch: pytest.MonkeyPatch,
    lifecycle_calls: dict[str, AsyncMock],
    fake_model: MagicMock,
) -> None:
    """An empty result must never be marked ready."""
    monkeypatch.setattr(parser, "parse_pdf", MagicMock(return_value=[parser.Page(1, "")]))

    run_ingest()

    assert lifecycle_calls["mark_failed"].await_args.args[2] == tasks.NO_TEXT_REASON
    fake_model.assert_not_called()
    lifecycle_calls["save_chunks"].assert_not_awaited()


@pytest.mark.parametrize("function", ["process_document", "give_up"])
def test_engine_is_closed_even_when_the_database_fails(
    monkeypatch: pytest.MonkeyPatch, function: str
) -> None:
    """Connections are released and the error is not hidden."""
    close_engine = AsyncMock()
    failure = AsyncMock(side_effect=OSError("db down"))
    monkeypatch.setattr(session, "get_engine", MagicMock())
    monkeypatch.setattr(session, "close_engine", close_engine)
    monkeypatch.setattr(lifecycle, "claim_document", failure)
    monkeypatch.setattr(lifecycle, "mark_gave_up", failure)

    with pytest.raises(OSError):
        asyncio.run(getattr(tasks, function)(uuid.uuid4(), "job-1"))

    close_engine.assert_awaited_once()


def test_task_passes_its_job_and_request_ids(monkeypatch: pytest.MonkeyPatch) -> None:
    """Logs carry the upload's request ID, and the claim carries the job ID."""
    seen: list[tuple[uuid.UUID, str, str | None]] = []

    async def fake_process(document_id: uuid.UUID, job_id: str) -> None:
        """Record what the task passed in."""
        seen.append((document_id, job_id, request_id_var.get()))

    monkeypatch.setattr(tasks, "process_document", fake_process)
    document_id = uuid.uuid4()

    tasks.ingest_document.apply(
        args=[str(document_id)], kwargs={"request_id": "req-9"}, task_id="job-9"
    )

    assert seen == [(document_id, "job-9", "req-9")]
    assert request_id_var.get() is None


@pytest.mark.parametrize(("attempt", "delay"), [(0, 30), (1, 60), (2, 120)])
def test_failures_are_retried_with_growing_delays(
    monkeypatch: pytest.MonkeyPatch, attempt: int, delay: int
) -> None:
    """Each retry waits twice as long as the one before."""
    monkeypatch.setattr(tasks, "process_document", AsyncMock(side_effect=OSError("db down")))
    give_up = AsyncMock()
    monkeypatch.setattr(tasks, "give_up", give_up)
    retry = MagicMock(return_value=Retry())
    monkeypatch.setattr(tasks.ingest_document, "retry", retry)

    result = tasks.ingest_document.apply(args=[str(uuid.uuid4())], retries=attempt)

    assert isinstance(result.result, Retry)
    assert retry.call_args.kwargs["countdown"] == delay
    give_up.assert_not_awaited()


def test_last_failure_marks_the_document_failed(monkeypatch: pytest.MonkeyPatch) -> None:
    """After the final retry the task stops and records the failure."""
    monkeypatch.setattr(tasks, "process_document", AsyncMock(side_effect=OSError("db down")))
    give_up = AsyncMock()
    monkeypatch.setattr(tasks, "give_up", give_up)
    document_id = uuid.uuid4()

    result = tasks.ingest_document.apply(
        args=[str(document_id)], retries=tasks.MAX_RETRIES, task_id="job-3"
    )

    assert result.successful()
    give_up.assert_awaited_once_with(document_id, "job-3")


def test_give_up_stores_a_readable_reason(
    monkeypatch: pytest.MonkeyPatch, lifecycle_calls: dict[str, AsyncMock]
) -> None:
    """The user sees a generic message, never internal error text."""
    monkeypatch.setattr(session, "get_engine", MagicMock())
    monkeypatch.setattr(session, "close_engine", AsyncMock())

    asyncio.run(tasks.give_up(uuid.uuid4(), "job-1"))

    assert lifecycle_calls["mark_gave_up"].await_args.args[2:] == ("job-1", tasks.GAVE_UP_REASON)


def test_all_retries_finish_before_a_document_counts_as_stale() -> None:
    """A re-upload must not start a second job while retries are still pending."""
    total_wait = sum(tasks.FIRST_RETRY_DELAY_SECONDS * 2**n for n in range(tasks.MAX_RETRIES))

    assert total_wait < lifecycle.STALE_AFTER.total_seconds()


def test_sweep_request_carries_no_data(monkeypatch: pytest.MonkeyPatch) -> None:
    """The sweep looks at the database itself, so the message is only the task name."""
    send_task = MagicMock()
    monkeypatch.setattr(queue.celery_app, "send_task", send_task)
    monkeypatch.setattr(queue, "enqueue_summary_sweep", REAL_ENQUEUE_SUMMARY_SWEEP)

    queue.enqueue_summary_sweep()

    assert send_task.call_args.args == (queue.SWEEP_TASK_NAME,)
    assert "args" not in send_task.call_args.kwargs
    assert send_task.call_args.kwargs["retry_policy"]["max_retries"] == 2


def test_unreachable_broker_fails_the_sweep_request_clearly(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Broker failures become QueueUnavailableError, like for ingestion."""
    monkeypatch.setattr(queue, "enqueue_summary_sweep", REAL_ENQUEUE_SUMMARY_SWEEP)
    monkeypatch.setattr(
        queue.celery_app, "send_task", MagicMock(side_effect=OperationalError("refused"))
    )

    with pytest.raises(queue.QueueUnavailableError):
        queue.enqueue_summary_sweep()


def test_a_finished_ingestion_requests_a_sweep(
    monkeypatch: pytest.MonkeyPatch, sweep_request: MagicMock
) -> None:
    """The summary starts at once, not at the next scheduled tick."""
    monkeypatch.setattr(tasks, "process_document", AsyncMock())

    tasks.ingest_document.apply(args=[str(uuid.uuid4())])

    sweep_request.assert_called_once_with()


def test_a_failed_ingestion_requests_no_sweep(
    monkeypatch: pytest.MonkeyPatch, sweep_request: MagicMock
) -> None:
    """Nothing became ready, so there is nothing new to summarise."""
    monkeypatch.setattr(tasks, "process_document", AsyncMock(side_effect=OSError("db down")))
    monkeypatch.setattr(tasks.ingest_document, "retry", MagicMock(return_value=Retry()))

    tasks.ingest_document.apply(args=[str(uuid.uuid4())])

    sweep_request.assert_not_called()


def test_a_down_queue_does_not_fail_a_finished_ingestion(
    monkeypatch: pytest.MonkeyPatch, sweep_request: MagicMock
) -> None:
    """The scheduled sweep will find the document, so the ingestion still counts as done."""
    monkeypatch.setattr(tasks, "process_document", AsyncMock())
    sweep_request.side_effect = queue.QueueUnavailableError("down")
    retry = MagicMock(return_value=Retry())
    monkeypatch.setattr(tasks.ingest_document, "retry", retry)

    result = tasks.ingest_document.apply(args=[str(uuid.uuid4())])

    assert result.successful()
    retry.assert_not_called()


def test_the_sweep_task_is_registered_and_scheduled() -> None:
    """The scheduler points at a task the worker knows, and drops stale ticks."""
    entry = celery_app.conf.beat_schedule["extract-due-summaries"]

    assert entry["task"] == queue.SWEEP_TASK_NAME
    assert entry["task"] in celery_app.tasks
    assert entry["schedule"] == tasks.SWEEP_INTERVAL_SECONDS
    assert entry["options"]["expires"] == tasks.SWEEP_INTERVAL_SECONDS


def test_the_scheduled_sweep_runs_before_a_waiting_summary_is_forgotten() -> None:
    """Waiting summaries are noticed within an hour of becoming due."""
    assert tasks.SWEEP_INTERVAL_SECONDS < summaries.RETRY_DELAY.total_seconds()


def test_sweep_task_runs_one_sweep_and_closes_the_engine(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Each task has its own event loop, so its database connections are closed after it."""
    sweep = AsyncMock()
    close_engine = AsyncMock()
    monkeypatch.setattr(summaries, "run_sweep", sweep)
    monkeypatch.setattr(session, "get_engine", MagicMock())
    monkeypatch.setattr(session, "close_engine", close_engine)

    result = tasks.sweep_policy_summaries.apply()

    assert result.successful()
    sweep.assert_awaited_once()
    close_engine.assert_awaited_once()


def test_engine_is_closed_even_when_the_sweep_crashes(monkeypatch: pytest.MonkeyPatch) -> None:
    """A crash must not leak connections into the next task."""
    monkeypatch.setattr(summaries, "run_sweep", AsyncMock(side_effect=OSError("db down")))
    monkeypatch.setattr(session, "get_engine", MagicMock())
    close_engine = AsyncMock()
    monkeypatch.setattr(session, "close_engine", close_engine)

    with pytest.raises(OSError):
        asyncio.run(tasks.process_sweep())

    close_engine.assert_awaited_once()


def test_read_chunks_passes_the_chunk_size_to_the_chunker(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The chunk-size experiment relies on this; the default stays the chunker's own."""
    chunk_pages = MagicMock(return_value=([], set()))
    monkeypatch.setattr(tasks.chunker, "chunk_pages", chunk_pages)
    monkeypatch.setattr(tasks.parser, "parse_pdf", MagicMock(return_value=[]))
    monkeypatch.setattr(tasks.tokenizer, "load_token_counter", MagicMock(return_value=len))
    settings = Settings(_env_file=None)

    tasks.read_chunks("abc", settings, max_tokens=800)
    tasks.read_chunks("abc", settings)

    sizes = [call.args[2] for call in chunk_pages.call_args_list]
    assert sizes == [800, tasks.chunker.MAX_TOKENS]
