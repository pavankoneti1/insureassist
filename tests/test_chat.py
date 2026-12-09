"""Tests for POST /chat. The database, Redis and the pipeline are faked."""
import json
import uuid
from collections.abc import AsyncIterator
from unittest.mock import AsyncMock, MagicMock

import pytest
from fastapi.testclient import TestClient

from app.api import chat
from app.core.logging import REQUEST_ID_HEADER
from app.db import session
from app.db.models import Document, DocumentStatus
from app.llm import gateway
from app.main import create_app
from app.rag import history, pipeline

DOCUMENT_ID = uuid.uuid4()
GOOD = pipeline.AnswerCheck([pipeline.Citation(1, "p.pdf", 7, 7, "D", "text")], [], False, None)
WARNED = pipeline.AnswerCheck([], [], False, pipeline.NO_SOURCE_WARNING)


@pytest.fixture(autouse=True)
def stored(monkeypatch: pytest.MonkeyPatch) -> AsyncMock:
    """Fake history and the stream's database session. Returns the save recorder."""
    save = AsyncMock()
    monkeypatch.setattr(history, "load_turns", AsyncMock(return_value=[]))
    monkeypatch.setattr(history, "save_turn", save)
    monkeypatch.setattr(session, "get_engine", MagicMock())
    return save


def fake_pipeline(monkeypatch: pytest.MonkeyPatch, *items: object) -> list[tuple]:
    """The pipeline yields the items, raising any exception. Returns the calls made."""
    calls: list[tuple] = []

    async def answer(*arguments: object) -> AsyncIterator[object]:
        """Record the call and stream."""
        calls.append(arguments)
        for item in items:
            if isinstance(item, Exception):
                raise item
            yield item

    monkeypatch.setattr(pipeline, "stream_answer", answer)
    return calls


def client(document_status: DocumentStatus | None = DocumentStatus.READY) -> TestClient:
    """An app whose database holds one document, or none."""
    database = MagicMock()
    found = None if document_status is None else Document(status=document_status)
    database.get = AsyncMock(return_value=found)
    application = create_app()
    application.dependency_overrides[session.get_session] = lambda: database
    return TestClient(application)


def ask(test_client: TestClient, **changes: object) -> object:
    """Post a question."""
    body = {"document_id": str(DOCUMENT_ID), "question": " Waiting period? "} | changes
    return test_client.post("/chat", json=body)


def events(response: object) -> list[tuple[str, dict]]:
    """Parse the Server-Sent Events."""
    parsed = []
    for block in response.text.strip().split("\n\n"):
        name, data = block.split("\n")
        parsed.append((name.removeprefix("event: "), json.loads(data.removeprefix("data: "))))
    return parsed


def test_answer_streams_tokens_sources_and_done(
    monkeypatch: pytest.MonkeyPatch, stored: AsyncMock
) -> None:
    """The full event sequence, with the turn saved."""
    calls = fake_pipeline(monkeypatch, "24 months\n", "[1].", GOOD)

    response = ask(client())

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    received = events(response)
    assert [name for name, _ in received] == ["session", "token", "token", "sources", "done"]
    assert received[1][1] == {"text": "24 months\n"}
    assert received[3][1]["citations"][0]["page_start"] == 7
    session_id = uuid.UUID(received[0][1]["session_id"])
    saved_session, saved_document, turn = stored.await_args.args
    assert (saved_session, saved_document) == (session_id, DOCUMENT_ID)
    assert turn == history.Turn("Waiting period?", "24 months\n[1].")
    assert calls[0][1] == DOCUMENT_ID


def test_session_id_is_reused_and_history_passed_on(monkeypatch: pytest.MonkeyPatch) -> None:
    """A follow-up continues the same conversation."""
    turns = [history.Turn("q", "a")]
    monkeypatch.setattr(history, "load_turns", AsyncMock(return_value=turns))
    calls = fake_pipeline(monkeypatch, "ok [1]", GOOD)
    session_id = uuid.uuid4()

    response = ask(client(), session_id=str(session_id))

    assert events(response)[0][1]["session_id"] == str(session_id)
    history.load_turns.assert_awaited_once_with(session_id, DOCUMENT_ID)
    assert calls[0][4] == turns


def test_unverified_answer_is_not_remembered(
    monkeypatch: pytest.MonkeyPatch, stored: AsyncMock
) -> None:
    """It is shown with its warning but not saved."""
    fake_pipeline(monkeypatch, "36 months", WARNED)

    received = events(ask(client()))

    assert received[2][1]["warning"] == pipeline.NO_SOURCE_WARNING
    stored.assert_not_awaited()


@pytest.mark.parametrize(
    ("items", "incomplete", "message"),
    [
        ([gateway.LLMUnavailableError("Try again.")], False, "Try again."),
        (["Half", gateway.LLMInterruptedError("Cut off.")], True, "Cut off."),
        ([OSError("db password=abc")], False, chat.UNEXPECTED_ERROR_MESSAGE),
    ],
    ids=["unavailable", "interrupted", "unexpected"],
)
def test_failures_become_a_safe_error_event(
    monkeypatch: pytest.MonkeyPatch,
    stored: AsyncMock,
    items: list,
    incomplete: bool,
    message: str,
) -> None:
    """The reply carries the request ID, no internals, and nothing is saved."""
    fake_pipeline(monkeypatch, *items)

    response = ask(client())

    received = events(response)
    assert [name for name, _ in received][-2:] == ["error", "done"]
    assert received[-2][1] == {
        "message": message,
        "incomplete": incomplete,
        "request_id": response.headers[REQUEST_ID_HEADER],
    }
    assert "password" not in response.text
    stored.assert_not_awaited()


@pytest.mark.parametrize(
    ("document_status", "expected"),
    [(None, 404), (DocumentStatus.QUEUED, 409), (DocumentStatus.FAILED, 409)],
)
def test_only_ready_documents_can_be_asked(
    monkeypatch: pytest.MonkeyPatch, document_status: DocumentStatus | None, expected: int
) -> None:
    """A normal error status, and the pipeline never runs."""
    calls = fake_pipeline(monkeypatch)

    assert ask(client(document_status)).status_code == expected
    assert calls == []


@pytest.mark.parametrize(
    "changes",
    [
        {"question": ""},
        {"question": "   "},
        {"question": "x" * 1001},
        {"document_id": "abc"},
        {"session_id": "abc"},
    ],
)
def test_invalid_requests_are_rejected(changes: dict) -> None:
    """Validation happens before anything else."""
    assert ask(client(), **changes).status_code == 422


@pytest.fixture
def trace_events():
    """Collect the trace events a request produces."""
    from types import SimpleNamespace

    from app.observability import tracing

    collected: list[tuple[str, dict]] = []
    collector = SimpleNamespace(add=lambda kind, body: collected.append((kind, body)))
    tracing.set_sender_for_tests(collector)
    yield collected
    tracing.set_sender_for_tests(None)
    tracing._current.set(None)


def test_an_answer_leaves_a_trace_with_the_question_answer_and_citations(
    monkeypatch: pytest.MonkeyPatch, trace_events: list
) -> None:
    fake_pipeline(monkeypatch, "24 months ", "[1].", GOOD)

    ask(client())

    traces = [body for kind, body in trace_events if kind == "trace-create"]
    assert traces[0]["name"] == "chat"
    assert traces[0]["input"] == "Waiting period?"
    assert traces[-1]["output"] == "24 months [1]."
    assert traces[-1]["metadata"] == {
        "cited": [1],
        "not_found": False,
        "warning": None,
        "cache_hit": False,
    }


def test_a_failed_answer_is_traced_with_the_error_type(
    monkeypatch: pytest.MonkeyPatch, trace_events: list
) -> None:
    fake_pipeline(monkeypatch, "partial ", gateway.LLMInterruptedError("cut"))

    ask(client())

    last = [body for kind, body in trace_events if kind == "trace-create"][-1]
    assert last["metadata"] == {"error": "LLMInterruptedError", "partial": True}
