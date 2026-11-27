"""Tests for JSON logging and the request ID middleware."""
import json
import logging
from collections.abc import Iterator

import pytest
from fastapi import FastAPI
from fastapi.responses import StreamingResponse
from fastapi.testclient import TestClient

from app.core.logging import (
    REQUEST_ID_HEADER,
    JsonFormatter,
    RequestContextMiddleware,
    configure_logging,
    request_id_var,
)


class CollectingHandler(logging.Handler):
    """Keep formatted log lines so a test can read them."""

    def __init__(self) -> None:
        """Format with the real JSON formatter."""
        super().__init__()
        self.setFormatter(JsonFormatter())
        self.entries: list[dict] = []

    def emit(self, record: logging.LogRecord) -> None:
        """Format at logging time, while the request ID is still set."""
        self.entries.append(json.loads(self.format(record)))


@pytest.fixture
def log_entries() -> Iterator[list[dict]]:
    """Collect every log line written by application loggers."""
    handler = CollectingHandler()
    app_logger = logging.getLogger("app")
    previous_level = app_logger.level
    app_logger.addHandler(handler)
    app_logger.setLevel(logging.DEBUG)
    yield handler.entries
    app_logger.removeHandler(handler)
    app_logger.setLevel(previous_level)


def build_app() -> FastAPI:
    """A tiny app with a normal route, a failing route and a failing stream."""
    application = FastAPI()
    application.add_middleware(RequestContextMiddleware)

    @application.get("/work")
    async def work() -> dict[str, str]:
        """Log something in the middle of a request."""
        logging.getLogger("app.test").info("working", extra={"document": "a.pdf"})
        return {"ok": "yes"}

    @application.get("/crash")
    async def crash() -> None:
        """Fail with an internal detail."""
        raise RuntimeError("secret internal detail")

    @application.get("/broken-stream")
    async def broken_stream() -> StreamingResponse:
        """Fail after the response has already started."""

        async def chunks() -> Iterator[str]:
            """Send one chunk, then fail."""
            yield "first"
            raise RuntimeError("stream broke")

        return StreamingResponse(chunks())

    return application


def summary(entries: list[dict]) -> dict:
    """Return the "request completed" line."""
    return next(entry for entry in entries if entry["message"] == "request completed")


def test_formatter_outputs_json_with_extra_fields() -> None:
    """Message arguments and extra fields both appear."""
    record = logging.makeLogRecord(
        {"msg": "took %s s", "args": (3,), "levelname": "INFO", "name": "x", "file": "a.pdf"}
    )

    entry = json.loads(JsonFormatter().format(record))

    assert entry["message"] == "took 3 s"
    assert entry["level"] == "INFO"
    assert entry["file"] == "a.pdf"
    assert entry["request_id"] is None


def test_every_line_of_a_request_has_the_same_id(log_entries: list[dict]) -> None:
    """The ID is shared by all lines and returned in the header."""
    response = TestClient(build_app()).get("/work")

    request_id = response.headers[REQUEST_ID_HEADER]
    assert len(log_entries) == 2
    assert {entry["request_id"] for entry in log_entries} == {request_id}


def test_each_request_gets_a_new_id() -> None:
    """Two requests never share a generated ID."""
    client = TestClient(build_app())

    first = client.get("/work").headers[REQUEST_ID_HEADER]
    second = client.get("/work").headers[REQUEST_ID_HEADER]

    assert first != second
    assert request_id_var.get() is None


def test_valid_incoming_id_is_kept() -> None:
    """A caller can pass its own ID through."""
    response = TestClient(build_app()).get("/work", headers={REQUEST_ID_HEADER: "abc-123"})

    assert response.headers[REQUEST_ID_HEADER] == "abc-123"


@pytest.mark.parametrize("unsafe", ["has space", "x" * 65, '{"level":"ERROR"}'])
def test_unsafe_incoming_id_is_replaced(unsafe: str) -> None:
    """Long or strange IDs are not trusted."""
    response = TestClient(build_app()).get("/work", headers={REQUEST_ID_HEADER: unsafe})

    assert response.headers[REQUEST_ID_HEADER] != unsafe


def test_summary_line_records_the_outcome(log_entries: list[dict]) -> None:
    """Method, path, status and duration are logged."""
    TestClient(build_app()).get("/work")

    line = summary(log_entries)
    assert (line["method"], line["path"], line["status_code"]) == ("GET", "/work", 200)
    assert line["duration_ms"] >= 0


def test_query_strings_and_headers_are_not_logged(log_entries: list[dict]) -> None:
    """Values that may hold secrets stay out of the logs."""
    TestClient(build_app()).get(
        "/work?token=query-secret", headers={"Authorization": "Bearer header-secret"}
    )

    logged = json.dumps(log_entries)
    assert "query-secret" not in logged
    assert "header-secret" not in logged


def test_crash_returns_generic_500_with_the_id(log_entries: list[dict]) -> None:
    """The client sees no internals, and the logs hold the details under the same ID."""
    response = TestClient(build_app()).get("/crash")

    assert response.status_code == 500
    assert response.json() == {
        "detail": "Internal server error",
        "request_id": response.headers[REQUEST_ID_HEADER],
    }
    error = next(entry for entry in log_entries if entry["level"] == "ERROR")
    assert error["request_id"] == response.headers[REQUEST_ID_HEADER]
    assert "secret internal detail" in error["exception"]
    assert summary(log_entries)["status_code"] == 500


def test_error_after_response_started_is_logged_and_raised(log_entries: list[dict]) -> None:
    """A half-sent response cannot become a 500."""
    with pytest.raises(RuntimeError, match="stream broke"):
        TestClient(build_app()).get("/broken-stream")

    assert any(entry["message"] == "unhandled error" for entry in log_entries)
    assert request_id_var.get() is None


def test_configure_logging_is_repeatable_and_silences_access_log() -> None:
    """Calling it twice leaves one JSON handler."""
    configure_logging("INFO")
    configure_logging("WARNING")

    root = logging.getLogger()
    json_handlers = [h for h in root.handlers if isinstance(h.formatter, JsonFormatter)]
    assert len(json_handlers) == 1
    assert root.level == logging.WARNING
    assert logging.getLogger("uvicorn.access").propagate is False
    assert logging.getLogger("uvicorn.error").propagate is True
    root.removeHandler(json_handlers[0])
