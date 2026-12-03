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


# --- the claim check ---

TRIAGE_RESULT = {
    "decision": "not_covered",
    "reasoning": "A 24-month waiting period applies [see waiting-0].",
    "cited_clauses": [
        {"id": "waiting-0", "label": "Waiting: Cataract", "pages": "5", "text": "24 months."},
        {"id": "chunk-2", "label": "", "pages": "3-4", "text": "Cataract is covered."},
    ],
    "tool_calls": [
        {"step": 1, "tool": "check_waiting_period", "arguments": "{}", "ok": True},
        {"step": 1, "tool": "search_policy", "arguments": "{}", "ok": False},
    ],
    "steps_used": 2,
    "warning": None,
    "prompt_version": "v1",
}


def decision_words(decision: str) -> str:
    """The label without its emoji, which Streamlit shows as the alert's icon instead."""
    return formatting.decision_label(decision).split(" ", 1)[1]


def claim_screen(monkeypatch: pytest.MonkeyPatch, outcome: object = TRIAGE_RESULT) -> tuple:
    """Open the claim check with a fake agent. Returns the screen and the calls it received."""
    calls: list[tuple] = []

    def triage(_client: object, document_id: str, incident: str) -> dict:
        """Record the call; raise or return the outcome."""
        calls.append((document_id, incident))
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    monkeypatch.setattr(api_client, "list_documents", lambda _: [document()])
    monkeypatch.setattr(api_client, "triage_claim", triage)
    screen = AppTest.from_file(APP_FILE, default_timeout=60).run()
    screen.radio[0].set_value("Check a claim").run()
    return screen, calls


def check_claim(screen: AppTest, incident: str = "Policy is 6 months old, cataract.") -> AppTest:
    """Type an incident and press the button."""
    screen.text_area[0].set_value(incident).run()
    return next(b for b in screen.button if b.label == "Check claim").click().run()


def test_the_claim_check_replaces_the_chat_box(monkeypatch: pytest.MonkeyPatch) -> None:
    """One mode at a time, and the chat is still there when the user switches back."""
    screen, _ = claim_screen(monkeypatch)

    assert not screen.exception
    assert len(screen.chat_input) == 0
    assert screen.text_area[0].label == "Describe what happened"

    screen.radio[0].set_value("Ask questions").run()

    assert len(screen.chat_input) == 1


def test_an_empty_incident_is_refused_without_calling_the_agent(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """No quota is spent, and the user is told what to do."""
    screen, calls = claim_screen(monkeypatch)

    screen = check_claim(screen, incident="   ")

    assert not screen.exception
    assert "Describe the incident first" in screen.warning[0].value
    assert calls == []


def test_the_opinion_is_shown_with_its_clauses_and_trace(monkeypatch: pytest.MonkeyPatch) -> None:
    """Decision in words, reasoning, cited clauses with pages, and what the agent did."""
    screen, calls = claim_screen(monkeypatch)

    screen = check_claim(screen)

    assert not screen.exception
    assert calls == [("doc-1", "Policy is 6 months old, cataract.")]
    assert screen.error[0].value == decision_words("not_covered")
    assert "waiting period applies" in screen.markdown[0].value
    labels = [expander.label for expander in screen.expander]
    assert labels == [
        formatting.escape_markdown("Waiting: Cataract, page 5"),
        formatting.escape_markdown("chunk-2, pages 3-4"),
        "How the agent checked",
    ]
    assert [t.value for t in screen.text] == [
        "24 months.",
        "Cataract is covered.",
        "Step 1: Checked a waiting period",
        "Step 1: Searched the policy (failed)",
    ]
    assert any("Steps used: 2" in c.value for c in screen.caption)
    assert any("not a decision on the claim" in c.value for c in screen.caption)


@pytest.mark.parametrize(
    ("decision", "shown"),
    [("likely_covered", "success"), ("needs_review", "warning")],
)
def test_each_decision_has_its_own_look_and_words(
    monkeypatch: pytest.MonkeyPatch, decision: str, shown: str
) -> None:
    """Not only colour: the label says it too."""
    screen, _ = claim_screen(monkeypatch, TRIAGE_RESULT | {"decision": decision})

    screen = check_claim(screen)

    box = getattr(screen, shown)[0]
    assert box.value == decision_words(decision)


def test_a_warning_from_the_agent_is_shown(monkeypatch: pytest.MonkeyPatch) -> None:
    """A result made more cautious says why."""
    result = TRIAGE_RESULT | {"decision": "needs_review", "warning": "No verifiable clause."}
    screen, _ = claim_screen(monkeypatch, result)

    screen = check_claim(screen)

    assert [w.value for w in screen.warning] == [
        decision_words("needs_review"),
        formatting.escape_markdown("No verifiable clause."),
    ]


def test_agent_text_is_shown_literally(monkeypatch: pytest.MonkeyPatch) -> None:
    """A model reply cannot add links or images."""
    hostile = TRIAGE_RESULT | {"reasoning": "![x](http://evil/?q=1) [click](http://evil)"}
    screen, _ = claim_screen(monkeypatch, hostile)

    screen = check_claim(screen)

    shown = screen.markdown[0].value
    assert "](" not in shown
    assert "![" not in shown


def test_a_failed_check_shows_the_reason_and_no_old_result(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A daily limit is explained, and an earlier opinion does not linger beside it."""
    screen, _ = claim_screen(monkeypatch)
    screen = check_claim(screen)
    assert "doc-1" in screen.session_state["claims"]
    monkeypatch.setattr(
        api_client,
        "triage_claim",
        lambda *_: (_ for _ in ()).throw(api_client.ApiError("Daily limit reached.")),
    )

    screen = check_claim(screen)

    assert not screen.exception
    assert "Daily limit reached" in screen.error[0].value
    assert "doc-1" not in screen.session_state["claims"]
    assert len(screen.expander) == 0


def test_the_opinion_survives_a_screen_refresh(monkeypatch: pytest.MonkeyPatch) -> None:
    """Changing mode and coming back does not lose it, and costs no new agent run."""
    screen, calls = claim_screen(monkeypatch)
    screen = check_claim(screen)

    screen.radio[0].set_value("Ask questions").run()
    screen.radio[0].set_value("Check a claim").run()

    assert screen.error[0].value == decision_words("not_covered")
    assert len(calls) == 1


def test_claim_labels_are_readable() -> None:
    """Decisions, clauses and tool steps read as plain words."""
    assert formatting.decision_label("needs_review") == "🔎 Needs human review"
    assert formatting.decision_label("odd") == "odd"
    assert formatting.clause_title({"id": "c", "label": "", "pages": "4"}) == "c, page 4"
    assert formatting.clause_title({"id": "c", "label": "L", "pages": "4-5"}) == "L, pages 4-5"
    assert formatting.tool_call_line({"step": 2, "tool": "weird", "ok": True}) == "Step 2: weird"


def test_the_claim_request_is_sent_with_a_long_timeout() -> None:
    """The agent makes several model calls, so the screen waits longer than for a chat reply."""
    seen: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        """Capture the request and answer."""
        seen.update(json.loads(request.content), url=str(request.url))
        seen["timeout"] = request.extensions["timeout"]
        return httpx.Response(200, json={"decision": "needs_review"})

    result = api_client.triage_claim(client_with(handler), "doc", "what happened")

    assert result == {"decision": "needs_review"}
    assert seen["document_id"] == "doc"
    assert seen["incident"] == "what happened"
    assert seen["url"].endswith("/claims/triage")
    assert seen["timeout"]["read"] == api_client.TRIAGE_TIMEOUT.read


def test_a_claim_refusal_becomes_a_readable_error() -> None:
    """The API's own explanation reaches the screen."""
    client = client_with(lambda _: httpx.Response(503, json={"detail": "Try again later."}))

    with pytest.raises(api_client.ApiError, match="Try again later."):
        api_client.triage_claim(client, "doc", "x")
