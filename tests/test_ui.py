"""Tests for the chat screen: its API client, text handling and page. No server is needed."""
import json
from collections.abc import Iterator
from pathlib import Path

import httpx
import pytest
from streamlit.testing.v1 import AppTest

from ui import api_client, formatting

APP_FILE = str(Path(__file__).resolve().parents[1] / "ui" / "streamlit_app.py")
CITATION = {
    "number": 1,
    "filename": "policy.pdf",
    "page_start": 7,
    "page_end": 7,
    "section_heading": "SECTION D",
    "content": "24 months of continuous coverage",
}


def client_with(handler: object) -> httpx.Client:
    """A client whose requests are answered by the handler."""
    return httpx.Client(base_url="http://api", transport=httpx.MockTransport(handler))


def event_stream(*events: tuple[str, dict]) -> str:
    """The API's streaming format."""
    return "".join(f"event: {name}\ndata: {json.dumps(data)}\n\n" for name, data in events)


def test_documents_are_listed_with_a_limit() -> None:
    """The list request is bounded."""

    def handler(request: httpx.Request) -> httpx.Response:
        """Check the query and reply."""
        assert request.url.params["limit"] == str(api_client.DOCUMENT_LIMIT)
        return httpx.Response(200, json=[{"document_id": "1"}])

    assert api_client.list_documents(client_with(handler)) == [{"document_id": "1"}]


@pytest.mark.parametrize(("status_code", "is_new"), [(202, True), (200, False)])
def test_upload_says_whether_the_file_is_new(status_code: int, is_new: bool) -> None:
    """202 is new and 200 is a duplicate."""
    client = client_with(lambda _: httpx.Response(status_code, json={"status": "queued"}))

    assert api_client.upload_document(client, "a.pdf", b"%PDF-")[1] is is_new


@pytest.mark.parametrize(
    ("response", "message"),
    [
        (httpx.Response(415, json={"detail": "The file is not a PDF."}), "not a PDF"),
        (httpx.Response(422, json={"detail": [{"loc": "x"}]}), "status 422"),
        (httpx.Response(502, text="<html>bad gateway</html>"), "status 502"),
    ],
)
def test_error_replies_become_readable_messages(response: httpx.Response, message: str) -> None:
    """The API's sentence is used when there is one."""
    client = client_with(lambda _: response)

    with pytest.raises(api_client.ApiError, match=message):
        api_client.list_documents(client)
    with pytest.raises(api_client.ApiError, match=message):
        list(api_client.stream_chat(client, "id", "q", None))


def test_unreachable_server_is_explained() -> None:
    """Connection problems do not show a traceback."""

    def refuse(_: httpx.Request) -> httpx.Response:
        """Fail to connect."""
        raise httpx.ConnectError("refused")

    with pytest.raises(api_client.ApiError, match="cannot be reached"):
        api_client.list_documents(client_with(refuse))
    with pytest.raises(api_client.ApiError, match="connection was lost"):
        list(api_client.stream_chat(client_with(refuse), "id", "q", None))


def test_chat_events_are_parsed_in_order() -> None:
    """Each event arrives as a name and its data."""
    sent: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        """Record the body and stream events."""
        sent.update(json.loads(request.content))
        return httpx.Response(
            200, text=event_stream(("token", {"text": "a\nb"}), ("done", {}))
        )

    events = list(api_client.stream_chat(client_with(handler), "doc", "q?", "sess"))

    assert events == [("token", {"text": "a\nb"}), ("done", {})]
    assert sent == {"document_id": "doc", "question": "q?", "session_id": "sess"}


@pytest.mark.parametrize(
    "body", [event_stream(("token", {"text": "half"})), "event: token\ndata: {bro"]
)
def test_truncated_stream_is_an_error(body: str) -> None:
    """An answer without "done", or with broken data, is not accepted as complete."""
    client = client_with(lambda _: httpx.Response(200, text=body))

    with pytest.raises(api_client.ApiError):
        list(api_client.stream_chat(client, "doc", "q", None))


def test_client_uses_the_configured_address() -> None:
    """Base address and timeouts are set."""
    client = api_client.create_client("http://api:8000")

    assert str(client.base_url).startswith("http://api:8000")
    assert client.timeout.connect == 5


def test_markdown_is_shown_literally() -> None:
    """Links and remote images cannot be created."""
    escaped = formatting.escape_markdown("![x](http://evil/?q=1) <b> $5 [1]\nnext")

    assert "![" not in escaped
    assert "](" not in escaped
    assert "<b>" not in escaped
    assert r"\[1\]" in escaped
    assert "  \nnext" in escaped


def test_labels() -> None:
    """Statuses and source titles are readable."""
    assert formatting.status_label("ready").endswith("Ready")
    assert formatting.status_label("odd") == "odd"
    assert formatting.source_title(CITATION) == "[1] policy.pdf, page 7"
    assert formatting.source_title(CITATION | {"page_end": 8}).endswith("pages 7-8")


def document(status: str = "ready", **changes: object) -> dict:
    """A document as the API returns it."""
    return {
        "document_id": "doc-1",
        "filename": "policy.pdf",
        "status": status,
        "error_message": None,
    } | changes


def run_screen(
    monkeypatch: pytest.MonkeyPatch, documents: list[dict], *events: object
) -> AppTest:
    """Start the page with a fake API."""

    def stream(*_: object) -> Iterator[tuple[str, dict]]:
        """Yield the events, raising any exception."""
        for event in events:
            if isinstance(event, Exception):
                raise event
            yield event

    monkeypatch.setattr(api_client, "list_documents", lambda _: documents)
    monkeypatch.setattr(api_client, "stream_chat", stream)
    screen = AppTest.from_file(APP_FILE, default_timeout=60)
    return screen.run()


def test_empty_state_explains_what_to_do(monkeypatch: pytest.MonkeyPatch) -> None:
    """Without a ready policy there is guidance and no chat box."""
    failed = document("failed", error_message="No text found.")

    screen = run_screen(monkeypatch, [failed])

    assert not screen.exception
    assert "No policy is ready yet" in screen.info[0].value
    assert len(screen.chat_input) == 0
    assert any("No text found" in c.value for c in screen.sidebar.caption)


def test_server_outage_is_shown(monkeypatch: pytest.MonkeyPatch) -> None:
    """A readable error instead of a crash."""

    def fail(_: object) -> list:
        """Pretend the API is down."""
        raise api_client.ApiError("Server is down")

    monkeypatch.setattr(api_client, "list_documents", fail)

    screen = AppTest.from_file(APP_FILE, default_timeout=60).run()

    assert not screen.exception
    assert "Server is down" in screen.error[0].value


def test_question_gets_an_answer_with_a_source(monkeypatch: pytest.MonkeyPatch) -> None:
    """The answer, its source and the session are kept."""
    screen = run_screen(
        monkeypatch,
        [document()],
        ("session", {"session_id": "sess-1"}),
        ("token", {"text": "24 months [1]"}),
        ("sources", {"citations": [CITATION], "warning": None, "not_found": False}),
        ("done", {}),
    )

    screen.chat_input[0].set_value("Waiting period?").run()

    assert not screen.exception
    messages = screen.session_state["chats"]["doc-1"]
    assert [m["role"] for m in messages] == ["user", "assistant"]
    assert messages[1]["text"] == "24 months [1]"
    assert screen.session_state["sessions"]["doc-1"] == "sess-1"
    assert "policy" in screen.expander[0].label
    assert screen.text[0].value == CITATION["content"]


@pytest.mark.parametrize(
    "events",
    [
        [
            ("token", {"text": "Half"}),
            ("error", {"message": "Cut off.", "incomplete": True, "request_id": "r1"}),
        ],
        [("token", {"text": "Half"}), api_client.ApiError("Cut off.")],
    ],
    ids=["error event", "lost connection"],
)
def test_failed_answer_is_marked_incomplete(
    monkeypatch: pytest.MonkeyPatch, events: list
) -> None:
    """The user is told not to rely on partial text."""
    screen = run_screen(monkeypatch, [document()], *events)

    screen.chat_input[0].set_value("q").run()

    assert not screen.exception
    shown = screen.error[0].value
    assert "Cut off" in shown
    assert "incomplete" in shown


def test_new_conversation_clears_the_messages(monkeypatch: pytest.MonkeyPatch) -> None:
    """History and session are forgotten."""
    screen = run_screen(
        monkeypatch,
        [document()],
        ("session", {"session_id": "s"}),
        ("token", {"text": "x"}),
        ("sources", {"citations": [], "warning": "No source.", "not_found": False}),
        ("done", {}),
    )
    screen.chat_input[0].set_value("q").run()
    assert screen.warning[0].value == "No source."

    next(b for b in screen.button if b.label == "New conversation").click().run()

    assert screen.session_state["chats"]["doc-1"] == []
    assert "doc-1" not in screen.session_state["sessions"]
