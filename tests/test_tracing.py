"""Tests for tracing. Nothing is sent anywhere: a fake sender collects the events."""

from datetime import UTC, datetime
from unittest.mock import MagicMock

import httpx
import pytest
from pydantic import SecretStr

from app.core.config import Settings
from app.observability import tracing


class FakeSender:
    """Collects events instead of sending them."""

    def __init__(self) -> None:
        self.events: list[tuple[str, dict]] = []

    def add(self, event_type: str, body: dict) -> None:
        self.events.append((event_type, body))

    def bodies(self, event_type: str) -> list[dict]:
        return [body for kind, body in self.events if kind == event_type]


@pytest.fixture
def sender():
    """A fake sender installed for the test, and removed afterwards."""
    fake = FakeSender()
    tracing.set_sender_for_tests(fake)
    yield fake
    tracing.set_sender_for_tests(None)
    tracing._current.set(None)


def test_a_started_trace_is_created_and_becomes_the_current_one(sender: FakeSender) -> None:
    trace = tracing.start_trace("chat", "Waiting period?", session_id="s1", tags=["eval"])

    body = sender.bodies("trace-create")[0]
    assert body["id"] == trace.trace_id
    assert (body["name"], body["input"], body["sessionId"]) == ("chat", "Waiting period?", "s1")
    assert body["tags"] == ["eval"]
    assert tracing.current_trace() is trace


def test_finish_updates_the_same_trace(sender: FakeSender) -> None:
    trace = tracing.start_trace("chat")

    trace.finish("24 months", {"cited": 1})

    update = sender.bodies("trace-create")[1]
    assert update["id"] == trace.trace_id
    assert update["output"] == "24 months"
    assert update["metadata"] == {"cited": 1}


def test_a_span_records_timing_input_output_and_metadata(sender: FakeSender) -> None:
    trace = tracing.start_trace("chat")

    with trace.span("rerank", {"candidates": 20}) as recorder:
        recorder.output = {"kept": 5}
        recorder.metadata["model"] = "minilm"

    span = sender.bodies("span-create")[0]
    assert span["traceId"] == trace.trace_id
    assert span["name"] == "rerank"
    assert (span["input"], span["output"]) == ({"candidates": 20}, {"kept": 5})
    assert span["metadata"] == {"model": "minilm"}
    assert span["level"] == "DEFAULT"
    assert span["startTime"] <= span["endTime"]


def test_a_failing_span_is_recorded_as_an_error_and_still_raises(sender: FakeSender) -> None:
    trace = tracing.start_trace("chat")

    with pytest.raises(ZeroDivisionError), trace.span("search"):
        1 / 0  # noqa: B018

    span = sender.bodies("span-create")[0]
    assert (span["level"], span["statusMessage"]) == ("ERROR", "ZeroDivisionError")


def test_a_generation_carries_model_tokens_and_cost(sender: FakeSender) -> None:
    trace = tracing.start_trace("chat")
    started = datetime(2026, 1, 1, tzinfo=UTC)

    trace.generation(
        "answer", "gemini/flash", [{"role": "user", "content": "Q"}], "A", started, started,
        prompt_tokens=100, completion_tokens=20, cost_usd=0.001,
    )

    generation = sender.bodies("generation-create")[0]
    assert generation["model"] == "gemini/flash"
    assert generation["usage"] == {
        "unit": "TOKENS", "input": 100, "output": 20, "total": 120, "totalCost": 0.001
    }
    assert generation["output"] == "A"


def test_missing_token_counts_are_left_out_not_zero(sender: FakeSender) -> None:
    trace = tracing.start_trace("chat")
    when = datetime(2026, 1, 1, tzinfo=UTC)

    trace.generation("answer", "m", [], "A", when, when)

    assert sender.bodies("generation-create")[0]["usage"] == {"unit": "TOKENS"}


def test_scores_attach_to_the_trace(sender: FakeSender) -> None:
    trace = tracing.start_trace("eval")

    trace.score("faithfulness", 0.75, "3 of 4 claims")

    score = sender.bodies("score-create")[0]
    assert score["traceId"] == trace.trace_id
    assert (score["name"], score["value"]) == ("faithfulness", 0.75)


def test_text_is_hidden_when_capture_is_off(monkeypatch: pytest.MonkeyPatch) -> None:
    fake = FakeSender()
    trace = tracing.Trace(fake, capture_text=False)

    trace.start("chat", "my private question")
    trace.finish("private answer")
    trace.generation("answer", "m", ["secret"], "private", *[datetime.now(UTC)] * 2)

    assert fake.bodies("trace-create")[0]["input"] == tracing.HIDDEN
    assert fake.bodies("trace-create")[1]["output"] == tracing.HIDDEN
    assert fake.bodies("generation-create")[0]["input"] == tracing.HIDDEN


def test_without_a_sender_everything_is_a_harmless_no_op() -> None:
    tracing.set_sender_for_tests(None)
    trace = tracing.current_trace()

    trace.start("chat", "q")
    with trace.span("search") as recorder:
        recorder.output = 1
    trace.score("x", 1.0)
    trace.finish("a")


def test_tracing_is_off_unless_both_keys_are_set() -> None:
    tracing.set_sender_for_tests(None)
    tracing._sender_ready = False

    only_public = Settings(
        _env_file=None, langfuse_public_key="pk", langfuse_secret_key=None
    )

    assert tracing.get_sender(only_public) is None
    tracing.set_sender_for_tests(None)


def test_sender_posts_batches_with_basic_auth(monkeypatch: pytest.MonkeyPatch) -> None:
    post = MagicMock(return_value=MagicMock(raise_for_status=MagicMock()))
    monkeypatch.setattr(httpx, "post", post)
    settings = Settings(
        _env_file=None,
        langfuse_host="http://langfuse:3000/",
        langfuse_public_key="pk",
        langfuse_secret_key=SecretStr("sk"),
    )
    sender = tracing.Sender(settings)

    sender.add("trace-create", {"id": "t1"})
    sender.flush()

    url = post.call_args.args[0]
    assert url == "http://langfuse:3000/api/public/ingestion"
    assert post.call_args.kwargs["auth"] == ("pk", "sk")
    event = post.call_args.kwargs["json"]["batch"][0]
    assert (event["type"], event["body"]) == ("trace-create", {"id": "t1"})
    assert sender.failures == 0


def test_a_failed_send_is_counted_and_never_raised(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(httpx, "post", MagicMock(side_effect=httpx.ConnectError("down")))
    sender = tracing.Sender(
        Settings(_env_file=None, langfuse_public_key="pk", langfuse_secret_key=SecretStr("sk"))
    )

    sender.add("trace-create", {"id": "t1"})
    sender.flush()

    assert sender.failures == 1
