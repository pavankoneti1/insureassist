"""Structured JSON logs, with one request ID attached to every line of a request."""
import json
import logging
import re
import sys
import time
import uuid
from contextvars import ContextVar
from datetime import UTC, datetime

from starlette.datastructures import Headers, MutableHeaders
from starlette.responses import JSONResponse
from starlette.types import ASGIApp, Message, Receive, Scope, Send

REQUEST_ID_HEADER = "X-Request-ID"
# A caller may send its own ID. Anything unusual is replaced, so nobody can inject junk into logs.
SAFE_REQUEST_ID = re.compile(r"[A-Za-z0-9-]{1,64}")

# A ContextVar keeps a separate value for each request, even while many run at once.
request_id_var: ContextVar[str | None] = ContextVar("request_id", default=None)

# Attributes every log record has. Anything else was passed with extra={...}.
STANDARD_ATTRIBUTES = set(vars(logging.makeLogRecord({}))) | {
    "message",
    "asctime",
    "taskName",
    "color_message",
}

logger = logging.getLogger(__name__)


class JsonFormatter(logging.Formatter):
    """Turn a log record into one line of JSON."""

    def format(self, record: logging.LogRecord) -> str:
        """Return the record, its extra fields and the current request ID as JSON."""
        entry = {k: v for k, v in vars(record).items() if k not in STANDARD_ATTRIBUTES}
        entry.update(
            timestamp=datetime.fromtimestamp(record.created, UTC).isoformat(),
            level=record.levelname,
            logger=record.name,
            message=record.getMessage(),
            request_id=request_id_var.get(),
        )
        if record.exc_info:
            entry["exception"] = self.formatException(record.exc_info)
        return json.dumps(entry, default=str)


def configure_logging(level: str) -> None:
    """Send all logs, including uvicorn's, to stdout as JSON. Safe to call more than once."""
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(JsonFormatter())

    root = logging.getLogger()
    for existing in list(root.handlers):
        if isinstance(existing.formatter, JsonFormatter):
            root.removeHandler(existing)
    root.addHandler(handler)
    root.setLevel(level)

    for name in ("uvicorn", "uvicorn.error"):
        uvicorn_logger = logging.getLogger(name)
        uvicorn_logger.handlers.clear()
        uvicorn_logger.propagate = True
    # Our middleware logs each request. Uvicorn's own line would repeat it and
    # include the query string, which may hold personal data.
    access_logger = logging.getLogger("uvicorn.access")
    access_logger.handlers.clear()
    access_logger.propagate = False


class RequestContextMiddleware:
    """Give each request an ID, log its outcome, and return the ID in a response header.

    Written as plain ASGI middleware so that streamed responses are not buffered.
    """

    def __init__(self, app: ASGIApp) -> None:
        """Wrap the next application in the chain."""
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        """Handle one connection."""
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        incoming_id = Headers(scope=scope).get(REQUEST_ID_HEADER, "")
        request_id = incoming_id if SAFE_REQUEST_ID.fullmatch(incoming_id) else uuid.uuid4().hex
        token = request_id_var.set(request_id)
        started_at = time.perf_counter()
        status_code: int | None = None

        async def send_with_request_id(message: Message) -> None:
            """Add the header to the response and remember the status code."""
            nonlocal status_code
            if message["type"] == "http.response.start":
                status_code = message["status"]
                MutableHeaders(scope=message)[REQUEST_ID_HEADER] = request_id
            await send(message)

        try:
            await self.app(scope, receive, send_with_request_id)
        except Exception:
            logger.exception("unhandled error")
            # Once a response has started it cannot be replaced.
            if status_code is not None:
                raise
            # The client gets a generic message and the ID, so a user can report it.
            # Details stay in the logs.
            error_response = JSONResponse(
                {"detail": "Internal server error", "request_id": request_id}, status_code=500
            )
            await error_response(scope, receive, send_with_request_id)
        finally:
            logger.info(
                "request completed",
                extra={
                    "method": scope["method"],
                    "path": scope["path"],
                    "status_code": status_code,
                    "duration_ms": round((time.perf_counter() - started_at) * 1000, 1),
                },
            )
            request_id_var.reset(token)
