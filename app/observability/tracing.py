"""Traces: a record of what one request did, step by step, sent to Langfuse.

A trace is one request (a question, a triage). It holds observations:
  - a span: a step with a start, an end and some data (a search, a rerank, a tool call);
  - a generation: one language-model call, with model, tokens, latency and cost;
  - scores: numbers attached afterwards (the evaluation attaches faithfulness).

Events are sent to Langfuse's public ingestion API by a background thread, so tracing never
slows an answer down. Tracing can never break one either: every failure is swallowed and
logged as a count. With no keys configured, every call here does nothing.
"""

import atexit
import logging
import queue
import threading
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import UTC, datetime
from typing import Any

import httpx

from app.core.config import Settings, get_settings

INGESTION_PATH = "/api/public/ingestion"
SEND_TIMEOUT_SECONDS = 5.0
# Events per request to Langfuse.
BATCH_SIZE = 50
# A full queue means Langfuse is down. New events are dropped rather than growing memory.
QUEUE_LIMIT = 10_000
HIDDEN = "[hidden]"

logger = logging.getLogger(__name__)


def now() -> datetime:
    """The current time, in UTC."""
    return datetime.now(UTC)


class Sender:
    """Sends events to Langfuse from a background thread."""

    def __init__(self, settings: Settings) -> None:
        self.url = settings.langfuse_host.rstrip("/") + INGESTION_PATH
        secret_key = settings.langfuse_secret_key
        self.auth = (
            settings.langfuse_public_key or "",
            secret_key.get_secret_value() if secret_key else "",
        )
        self.events: queue.Queue[dict[str, Any]] = queue.Queue(maxsize=QUEUE_LIMIT)
        self.failures = 0
        threading.Thread(target=self.work, name="langfuse-sender", daemon=True).start()

    def add(self, event_type: str, body: dict[str, Any]) -> None:
        """Queue one event. Drops it if the queue is full."""
        event = {
            "id": str(uuid.uuid4()),
            "type": event_type,
            "timestamp": now().isoformat(),
            "body": body,
        }
        try:
            self.events.put_nowait(event)
        except queue.Full:
            self.failures += 1

    def work(self) -> None:
        """Take events off the queue, a batch at a time, until the process ends."""
        while True:
            batch = [self.events.get()]
            while len(batch) < BATCH_SIZE:
                try:
                    batch.append(self.events.get_nowait())
                except queue.Empty:
                    break
            self.send(batch)
            for _ in batch:
                self.events.task_done()

    def send(self, batch: list[dict[str, Any]]) -> None:
        """Post one batch. A failure is counted, never raised."""
        try:
            response = httpx.post(
                self.url, json={"batch": batch}, auth=self.auth, timeout=SEND_TIMEOUT_SECONDS
            )
            response.raise_for_status()
        except Exception as error:  # noqa: BLE001 - tracing must never break the app
            self.failures += 1
            logger.warning(
                "trace batch not sent", extra={"error": type(error).__name__, "events": len(batch)}
            )

    def flush(self) -> None:
        """Wait until every queued event has been sent."""
        self.events.join()


class SpanRecorder:
    """What a span collects while it runs: set `output` and `metadata` before it ends."""

    def __init__(self) -> None:
        self.output: Any = None
        self.metadata: dict[str, Any] = {}


class Trace:
    """One request's trace. Does nothing when there is no sender (tracing off)."""

    def __init__(self, sender: Sender | None, capture_text: bool = True) -> None:
        self.sender = sender
        self.capture_text = capture_text
        self.trace_id = str(uuid.uuid4())

    def hide(self, value: Any) -> Any:
        """Replace text with a placeholder when the settings say not to store it."""
        return value if self.capture_text or value is None else HIDDEN

    def emit(self, event_type: str, body: dict[str, Any]) -> None:
        """Queue an event for this trace."""
        if self.sender is not None:
            self.sender.add(event_type, body)

    def start(
        self,
        name: str,
        input_text: Any = None,
        session_id: str | None = None,
        metadata: dict[str, Any] | None = None,
        tags: list[str] | None = None,
    ) -> None:
        """Create the trace in Langfuse."""
        self.emit(
            "trace-create",
            {
                "id": self.trace_id,
                "name": name,
                "input": self.hide(input_text),
                "sessionId": session_id,
                "metadata": metadata or {},
                "tags": tags or [],
                "timestamp": now().isoformat(),
            },
        )

    def finish(self, output: Any = None, metadata: dict[str, Any] | None = None) -> None:
        """Add the result to the trace. Sending the same id again updates the trace."""
        self.emit(
            "trace-create",
            {"id": self.trace_id, "output": self.hide(output), "metadata": metadata or {}},
        )

    @contextmanager
    def span(
        self, name: str, input_value: Any = None, metadata: dict[str, Any] | None = None
    ) -> Iterator[SpanRecorder]:
        """Time a step. An exception inside it is recorded and still raised."""
        recorder = SpanRecorder()
        started_at = now()
        level, status = "DEFAULT", None
        try:
            yield recorder
        except BaseException as error:
            level, status = "ERROR", type(error).__name__
            raise
        finally:
            self.emit(
                "span-create",
                {
                    "id": str(uuid.uuid4()),
                    "traceId": self.trace_id,
                    "name": name,
                    "startTime": started_at.isoformat(),
                    "endTime": now().isoformat(),
                    "input": input_value,
                    "output": recorder.output,
                    "metadata": (metadata or {}) | recorder.metadata,
                    "level": level,
                    "statusMessage": status,
                },
            )

    def generation(  # noqa: PLR0913 - one field per thing Langfuse shows
        self,
        name: str,
        model: str,
        messages: Any,
        output: Any,
        started_at: datetime,
        ended_at: datetime,
        prompt_tokens: int | None = None,
        completion_tokens: int | None = None,
        cost_usd: float | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        """Record one language-model call."""
        usage: dict[str, Any] = {"unit": "TOKENS"}
        if prompt_tokens is not None:
            usage["input"] = prompt_tokens
        if completion_tokens is not None:
            usage["output"] = completion_tokens
        if prompt_tokens is not None and completion_tokens is not None:
            usage["total"] = prompt_tokens + completion_tokens
        if cost_usd is not None:
            usage["totalCost"] = cost_usd
        self.emit(
            "generation-create",
            {
                "id": str(uuid.uuid4()),
                "traceId": self.trace_id,
                "name": name,
                "model": model,
                "startTime": started_at.isoformat(),
                "endTime": ended_at.isoformat(),
                "input": self.hide(messages),
                "output": self.hide(output),
                "usage": usage,
                "metadata": metadata or {},
            },
        )

    def score(self, name: str, value: float, comment: str | None = None) -> None:
        """Attach a number to the trace, such as faithfulness."""
        self.emit(
            "score-create",
            {
                "id": str(uuid.uuid4()),
                "traceId": self.trace_id,
                "name": name,
                "value": value,
                "comment": comment,
            },
        )


_sender: Sender | None = None
_sender_ready = False
_sender_lock = threading.Lock()
_current: ContextVar[Trace | None] = ContextVar("current_trace", default=None)


def get_sender(settings: Settings | None = None) -> Sender | None:
    """Return the shared sender, or None if tracing is not configured."""
    global _sender, _sender_ready  # noqa: PLW0603 - one sender per process
    with _sender_lock:
        if not _sender_ready:
            settings = settings or get_settings()
            if settings.langfuse_public_key and settings.langfuse_secret_key:
                _sender = Sender(settings)
                atexit.register(flush)
            _sender_ready = True
        return _sender


def set_sender_for_tests(sender: Sender | None) -> None:
    """Install (or remove) the sender. Tests use this; so do tools that bring their own."""
    global _sender, _sender_ready  # noqa: PLW0603
    with _sender_lock:
        _sender, _sender_ready = sender, True


def start_trace(
    name: str,
    input_text: Any = None,
    session_id: str | None = None,
    metadata: dict[str, Any] | None = None,
    tags: list[str] | None = None,
) -> Trace:
    """Begin a trace for the current request and make it the one other code adds to."""
    settings = get_settings()
    trace = Trace(get_sender(settings), settings.trace_capture_text)
    trace.start(name, input_text, session_id, metadata, tags)
    _current.set(trace)
    return trace


def current_trace() -> Trace:
    """Return the current request's trace, or a do-nothing one outside any request."""
    return _current.get() or Trace(None)


def flush() -> None:
    """Send everything still queued. Call before the process exits."""
    if _sender is not None:
        _sender.flush()
