"""Tests for the LLM gateway. Providers are faked: no keys, network or quota are used."""
import asyncio
import logging
from collections.abc import AsyncIterator
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from pydantic import BaseModel

from app.core.config import Settings
from app.llm import ask_cli, gateway

MESSAGES = [{"role": "user", "content": "secret question"}]


def make_settings(**changes: object) -> Settings:
    """Settings with fake keys, ignoring the real .env."""
    values = {
        "gemini_api_key": "gemini-key",
        "groq_api_key": "groq-key",
        "primary_model": "primary",
        "fallback_model": "fallback",
        "llm_timeout_seconds": 1,
    }
    return Settings(_env_file=None, **(values | changes))


def piece(text: str | None = None, finish: str | None = None) -> SimpleNamespace:
    """One streamed chunk."""
    choice = SimpleNamespace(delta=SimpleNamespace(content=text), finish_reason=finish)
    return SimpleNamespace(choices=[choice], usage=None)


def usage_only() -> SimpleNamespace:
    """The final chunk that carries token counts."""
    return SimpleNamespace(
        choices=[], usage=SimpleNamespace(prompt_tokens=12, completion_tokens=3)
    )


async def stream(*items: object) -> AsyncIterator[object]:
    """Yield chunks; raise exceptions; a float means a pause in seconds."""
    for item in items:
        if isinstance(item, Exception):
            raise item
        if isinstance(item, float):
            await asyncio.sleep(item)
            continue
        yield item


def fake_provider(monkeypatch: pytest.MonkeyPatch, *replies: object) -> AsyncMock:
    """Each call to the provider returns or raises the next reply."""
    completion = AsyncMock(side_effect=list(replies))
    monkeypatch.setattr(gateway.litellm, "acompletion", completion)
    return completion


def collect(settings: Settings, received: list[str] | None = None) -> list[str]:
    """Run the gateway and gather the text, even if it fails part way."""
    received = [] if received is None else received

    async def run() -> None:
        """Consume the stream."""
        async for text in gateway.stream_reply(MESSAGES, settings):
            received.append(text)

    asyncio.run(run())
    return received


def test_primary_reply_is_streamed(monkeypatch: pytest.MonkeyPatch) -> None:
    """Pieces arrive in order, using the primary model and its key."""
    completion = fake_provider(
        monkeypatch, stream(piece("The "), piece("answer"), piece(finish="stop"), usage_only())
    )

    assert collect(make_settings()) == ["The ", "answer"]
    options = completion.await_args.kwargs
    assert (options["model"], options["api_key"]) == ("primary", "gemini-key")
    assert options["stream"] is True
    assert options["timeout"] == 1
    assert options["num_retries"] == gateway.RETRIES_PER_MODEL
    assert completion.await_count == 1


@pytest.mark.parametrize(
    "first_reply",
    [
        RuntimeError("rate limited"),
        stream(ConnectionError("dropped before any text")),
        stream(piece(finish="stop")),
        stream(piece(finish="content_filter")),
    ],
    ids=["call fails", "stream fails early", "empty reply", "blocked reply"],
)
def test_fallback_is_used_when_no_text_arrived(
    monkeypatch: pytest.MonkeyPatch, first_reply: object
) -> None:
    """The user gets the fallback's answer and notices nothing."""
    completion = fake_provider(monkeypatch, first_reply, stream(piece("From fallback")))

    assert collect(make_settings()) == ["From fallback"]
    options = completion.await_args.kwargs
    assert (options["model"], options["api_key"]) == ("fallback", "groq-key")


def test_slow_provider_times_out_and_falls_back(monkeypatch: pytest.MonkeyPatch) -> None:
    """A silent stream is abandoned."""
    fake_provider(monkeypatch, stream(1.0, piece("late")), stream(piece("quick")))

    assert collect(make_settings(llm_timeout_seconds=0.05)) == ["quick"]


@pytest.mark.parametrize(
    "broken",
    [
        stream(piece("Half "), ConnectionError("dropped")),
        stream(piece("Half "), piece(finish="length")),
    ],
    ids=["connection lost", "length limit"],
)
def test_no_fallback_after_text_was_sent(
    monkeypatch: pytest.MonkeyPatch, broken: object
) -> None:
    """The partial answer is flagged as interrupted, never mixed with another model's."""
    completion = fake_provider(monkeypatch, broken, stream(piece("other answer")))
    received: list[str] = []

    with pytest.raises(gateway.LLMInterruptedError):
        collect(make_settings(), received)

    assert received == ["Half "]
    assert completion.await_count == 1


def test_error_when_every_model_fails(monkeypatch: pytest.MonkeyPatch) -> None:
    """A friendly error with no provider details."""
    fake_provider(monkeypatch, RuntimeError("key=abc"), RuntimeError("boom"))

    with pytest.raises(gateway.LLMUnavailableError, match="try again") as raised:
        collect(make_settings())

    assert "abc" not in str(raised.value)


def test_model_without_a_key_is_skipped(monkeypatch: pytest.MonkeyPatch) -> None:
    """Only configured providers are called."""
    completion = fake_provider(monkeypatch, stream(piece("ok")))

    assert collect(make_settings(gemini_api_key=None)) == ["ok"]
    assert completion.await_args.kwargs["model"] == "fallback"


def test_no_keys_means_unavailable(monkeypatch: pytest.MonkeyPatch) -> None:
    """Nothing is called."""
    completion = fake_provider(monkeypatch)

    with pytest.raises(gateway.LLMUnavailableError):
        collect(make_settings(gemini_api_key=None, groq_api_key=None))

    completion.assert_not_awaited()


def test_logs_have_counts_but_no_text_or_keys(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """Prompts, answers, keys and error messages stay out of the logs."""
    caplog.set_level(logging.DEBUG, logger="app.llm.gateway")
    fake_provider(
        monkeypatch,
        RuntimeError("secret provider message"),
        stream(piece("secret answer"), usage_only()),
    )

    collect(make_settings())

    summary = caplog.records[-1]
    assert (summary.model, summary.prompt_tokens, summary.completion_tokens) == ("fallback", 12, 3)
    logged = " ".join(str(vars(record)) for record in caplog.records)
    for secret in ("secret question", "secret answer", "secret provider", "groq-key"):
        assert secret not in logged


def test_library_logs_go_only_through_our_handlers() -> None:
    """LiteLLM prints no second copy and no debug messages with prompts."""
    library_logger = logging.getLogger("LiteLLM")

    assert library_logger.handlers == []
    assert library_logger.propagate is True
    assert library_logger.level == logging.WARNING


def test_empty_settings_lines_keep_the_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    """Compose passes empty strings for unset variables."""
    monkeypatch.setenv("PRIMARY_MODEL", "")
    monkeypatch.setenv("GEMINI_API_KEY", "")

    settings = Settings(_env_file=None)

    assert settings.primary_model.startswith("gemini/")
    assert settings.gemini_api_key is None


def test_keys_are_hidden_when_settings_are_printed() -> None:
    """Printing settings does not reveal keys."""
    assert "gemini-key" not in repr(make_settings())


def test_ask_command_prints_the_reply(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The pieces are printed as one answer."""
    monkeypatch.setattr(ask_cli, "configure_logging", lambda _level: None)
    fake_provider(monkeypatch, stream(piece("Hello "), piece("there")))
    monkeypatch.setattr(ask_cli, "get_settings", make_settings)

    ask_cli.main(["hi"])

    assert "Hello there" in capsys.readouterr().out


def test_ask_command_exits_cleanly_on_failure(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """No traceback for the user."""
    monkeypatch.setattr(ask_cli, "configure_logging", lambda _level: None)
    monkeypatch.setattr(
        ask_cli, "get_settings", lambda: make_settings(gemini_api_key=None, groq_api_key=None)
    )

    with pytest.raises(SystemExit) as stopped:
        ask_cli.main(["hi"])

    assert stopped.value.code == 1
    assert "try again" in capsys.readouterr().err


# --- limits, JSON replies and tool calls (Phase 4) ---


class Verdict(BaseModel):
    """A small schema for the JSON tests."""

    decision: str


ONE_TOOL = [{"type": "function"}]


def quota_error() -> Exception:
    """The error a provider raises when its limit is reached."""
    return gateway.litellm.RateLimitError("limit", llm_provider="test", model="test")


def whole(
    content: str | None = None, tool_calls: list[object] | None = None, finish: str = "stop"
) -> SimpleNamespace:
    """A complete, non-streamed reply."""
    message = SimpleNamespace(content=content, tool_calls=tool_calls)
    choice = SimpleNamespace(message=message, finish_reason=finish)
    return SimpleNamespace(choices=[choice], usage=None)


def tool_call(name: str, arguments: str | None, call_id: str = "call-1") -> SimpleNamespace:
    """One tool call as a provider returns it."""
    return SimpleNamespace(id=call_id, function=SimpleNamespace(name=name, arguments=arguments))


def test_every_model_at_its_limit_is_a_quota_error(monkeypatch: pytest.MonkeyPatch) -> None:
    """Callers can tell "try again tomorrow" from "something broke"."""
    fake_provider(monkeypatch, quota_error(), stream(quota_error()))

    with pytest.raises(gateway.LLMQuotaExhaustedError, match="try again"):
        collect(make_settings())


def test_quota_error_is_also_an_unavailable_error(monkeypatch: pytest.MonkeyPatch) -> None:
    """Existing handlers of LLMUnavailableError keep working."""
    fake_provider(monkeypatch, quota_error(), quota_error())

    with pytest.raises(gateway.LLMUnavailableError):
        collect(make_settings())


def test_status_429_counts_as_a_quota_error() -> None:
    """Some providers report limits only through the status code."""
    error = RuntimeError("too many")
    error.status_code = 429  # type: ignore[attr-defined]

    assert gateway.is_quota_error(error)
    assert not gateway.is_quota_error(RuntimeError("boom"))


def test_mixed_failures_are_not_a_quota_error(monkeypatch: pytest.MonkeyPatch) -> None:
    """If one model broke for another reason, waiting a day may not help."""
    fake_provider(monkeypatch, quota_error(), RuntimeError("boom"))

    with pytest.raises(gateway.LLMUnavailableError) as raised:
        collect(make_settings())

    assert not isinstance(raised.value, gateway.LLMQuotaExhaustedError)


def test_no_keys_is_not_a_quota_error() -> None:
    """Nothing was tried, so no limit was hit."""
    with pytest.raises(gateway.LLMUnavailableError) as raised:
        collect(make_settings(gemini_api_key=None, groq_api_key=None))

    assert not isinstance(raised.value, gateway.LLMQuotaExhaustedError)


def test_json_reply_asks_for_the_schema(monkeypatch: pytest.MonkeyPatch) -> None:
    """The text is returned as is, and the schema is sent to the provider."""
    completion = fake_provider(monkeypatch, whole('{"decision": "covered"}'))

    text = asyncio.run(gateway.complete_json(MESSAGES, make_settings(), Verdict))

    assert text == '{"decision": "covered"}'
    options = completion.await_args.kwargs
    assert options["response_format"] == gateway.json_response_format(Verdict)
    assert options["response_format"]["json_schema"]["name"] == "Verdict"
    assert "stream" not in options
    assert options["model"] == "primary"


@pytest.mark.parametrize(
    "first_reply",
    [RuntimeError("down"), whole(None), whole("", finish="stop"), whole('{"deci', finish="length")],
    ids=["call fails", "no text", "empty text", "cut off"],
)
def test_json_reply_falls_back_when_unusable(
    monkeypatch: pytest.MonkeyPatch, first_reply: object
) -> None:
    """A cut-off JSON text is never returned: half a JSON is useless."""
    completion = fake_provider(monkeypatch, first_reply, whole('{"decision": "ok"}'))

    text = asyncio.run(gateway.complete_json(MESSAGES, make_settings(), Verdict))

    assert text == '{"decision": "ok"}'
    assert completion.await_args.kwargs["model"] == "fallback"


def test_json_reply_raises_quota_error_when_limits_are_hit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The background extractor relies on this to wait instead of failing."""
    fake_provider(monkeypatch, quota_error(), quota_error())

    with pytest.raises(gateway.LLMQuotaExhaustedError):
        asyncio.run(gateway.complete_json(MESSAGES, make_settings(), Verdict))


def test_tool_calls_are_read_from_the_reply(monkeypatch: pytest.MonkeyPatch) -> None:
    """Names, ids and the raw argument text are kept; a missing argument text becomes {}."""
    calls = [tool_call("search_policy", '{"query": "x"}'), tool_call("list_exclusions", None, "c2")]
    completion = fake_provider(monkeypatch, whole(tool_calls=calls, finish="tool_calls"))
    tools = [{"type": "function", "function": {"name": "search_policy"}}]

    turn = asyncio.run(gateway.complete_with_tools(MESSAGES, tools, make_settings()))

    assert [(c.id, c.name, c.arguments) for c in turn.tool_calls] == [
        ("call-1", "search_policy", '{"query": "x"}'),
        ("c2", "list_exclusions", "{}"),
    ]
    assert turn.content is None
    assert turn.model == "primary"
    options = completion.await_args.kwargs
    assert options["tools"] == tools
    assert options["tool_choice"] == "auto"


def test_turn_becomes_an_assistant_message(monkeypatch: pytest.MonkeyPatch) -> None:
    """The conversation can be continued with the model's own tool calls."""
    fake_provider(monkeypatch, whole(tool_calls=[tool_call("list_exclusions", "{}")]))

    turn = asyncio.run(gateway.complete_with_tools(MESSAGES, ONE_TOOL, make_settings()))

    assert turn.as_message() == {
        "role": "assistant",
        "content": None,
        "tool_calls": [
            {
                "id": "call-1",
                "type": "function",
                "function": {"name": "list_exclusions", "arguments": "{}"},
            }
        ],
    }


def test_text_turn_has_no_tool_calls_key(monkeypatch: pytest.MonkeyPatch) -> None:
    """A plain answer is a plain message."""
    fake_provider(monkeypatch, whole("Final answer"))

    turn = asyncio.run(gateway.complete_with_tools(MESSAGES, ONE_TOOL, make_settings()))

    assert turn.as_message() == {"role": "assistant", "content": "Final answer"}


def test_without_tools_the_tool_options_are_left_out(monkeypatch: pytest.MonkeyPatch) -> None:
    """Used for the forced final answer on the last step."""
    completion = fake_provider(monkeypatch, whole("Done"))

    asyncio.run(gateway.complete_with_tools(MESSAGES, [], make_settings()))

    assert "tools" not in completion.await_args.kwargs
    assert "tool_choice" not in completion.await_args.kwargs


def test_turn_with_nothing_in_it_falls_back(monkeypatch: pytest.MonkeyPatch) -> None:
    """Neither text nor tool calls means the model gave us nothing to work with."""
    completion = fake_provider(monkeypatch, whole(None, tool_calls=[]), whole("From fallback"))

    turn = asyncio.run(gateway.complete_with_tools(MESSAGES, ONE_TOOL, make_settings()))

    assert turn.content == "From fallback"
    assert completion.await_args.kwargs["model"] == "fallback"


def test_whole_reply_logs_have_counts_but_no_text(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """Prompts and answers stay out of the logs for non-streamed calls too."""
    caplog.set_level(logging.DEBUG, logger="app.llm.gateway")
    fake_provider(monkeypatch, RuntimeError("secret provider message"), whole("secret answer"))

    asyncio.run(gateway.complete_with_tools(MESSAGES, [], make_settings()))

    logged = " ".join(str(vars(record)) for record in caplog.records)
    for secret in ("secret question", "secret answer", "secret provider", "groq-key"):
        assert secret not in logged


def test_limits_are_removed_from_the_schema_sent_to_providers() -> None:
    """Gemini rejects schemas with size limits; the structure is all it needs."""
    schema = {
        "type": "object",
        "properties": {
            "name": {"type": "string", "maxLength": 200, "minLength": 1},
            "tags": {"type": "array", "maxItems": 5, "items": {"type": "integer", "minimum": 0}},
            "maybe": {"anyOf": [{"type": "string", "maxLength": 9}, {"type": "null"}]},
        },
        "$defs": {
            "Inner": {"type": "object", "properties": {"n": {"type": "integer", "maximum": 3}}}
        },
    }

    stripped = gateway.strip_limits(schema)

    assert stripped == {
        "type": "object",
        "properties": {
            "name": {"type": "string"},
            "tags": {"type": "array", "items": {"type": "integer"}},
            "maybe": {"anyOf": [{"type": "string"}, {"type": "null"}]},
        },
        "$defs": {"Inner": {"type": "object", "properties": {"n": {"type": "integer"}}}},
    }
    assert schema["properties"]["name"]["maxLength"] == 200


def test_a_field_named_like_a_limit_is_kept() -> None:
    """Only schema keywords are removed, never the names of the author's fields."""
    schema = {"type": "object", "properties": {"minimum": {"type": "integer", "minimum": 1}}}

    assert gateway.strip_limits(schema) == {
        "type": "object",
        "properties": {"minimum": {"type": "integer"}},
    }


def test_real_policy_schema_loses_every_limit() -> None:
    """The project's own schema, as the providers will see it."""
    from app.ingestion.schemas import PolicySummary

    sent = str(gateway.json_response_format(PolicySummary))

    for keyword in gateway.LIMIT_KEYWORDS:
        assert f"'{keyword}'" not in sent
    assert "waiting_periods" in sent


def test_require_all_properties_marks_nested_fields_required() -> None:
    """Fields with defaults must still be asked for, or the provider leaves them out."""
    schema = {
        "type": "object",
        "properties": {"a": {"type": "string"}, "b": {"$ref": "#/$defs/Inner"}},
        "$defs": {"Inner": {"type": "object", "properties": {"c": {"type": "integer"}}}},
    }

    required = gateway.require_all_properties(schema)

    assert required["required"] == ["a", "b"]
    assert required["$defs"]["Inner"]["required"] == ["c"]
    assert "required" not in schema


def test_require_all_properties_keeps_a_field_named_required() -> None:
    """A property called "properties" or "required" is a name, not a keyword."""
    schema = {"type": "object", "properties": {"required": {"type": "string"}}}

    assert gateway.require_all_properties(schema)["required"] == ["required"]


def test_real_policy_schema_requires_exclusions_and_insurer() -> None:
    """Regression: Gemini returned no insurer and no exclusions when they were optional."""
    from app.ingestion.schemas import PolicySummary

    sent = gateway.json_response_format(PolicySummary)["json_schema"]["schema"]

    assert set(sent["required"]) == {
        "policy_number", "insurer", "sum_insured", "waiting_periods", "exclusions"
    }


def test_json_reply_can_ask_for_a_bigger_output_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    """Long JSON needs more room than a chat answer; the default stays small."""
    completion = fake_provider(monkeypatch, whole("{}"), whole("{}"))

    asyncio.run(gateway.complete_json(MESSAGES, make_settings(), Verdict, max_tokens=9000))
    assert completion.await_args.kwargs["max_tokens"] == 9000

    asyncio.run(gateway.complete_json(MESSAGES, make_settings(), Verdict))
    assert completion.await_args.kwargs["max_tokens"] == gateway.MAX_OUTPUT_TOKENS


class RecordingSender:
    """Collects trace events instead of sending them."""

    def __init__(self) -> None:
        self.events: list[tuple[str, dict]] = []

    def add(self, event_type: str, body: dict) -> None:
        self.events.append((event_type, body))


@pytest.fixture
def recorded_trace():
    """An active trace whose events are collected."""
    from app.observability import tracing

    sender = RecordingSender()
    tracing.set_sender_for_tests(sender)
    tracing.start_trace("test")
    yield sender
    tracing.set_sender_for_tests(None)
    tracing._current.set(None)


def test_a_streamed_reply_is_recorded_as_a_generation(
    monkeypatch: pytest.MonkeyPatch, recorded_trace: RecordingSender
) -> None:
    """The trace shows the model, the full text, the token counts and the finish reason."""
    fake_provider(
        monkeypatch, stream(piece("The "), piece("answer"), piece(finish="stop"), usage_only())
    )
    monkeypatch.setattr(gateway.litellm, "cost_per_token", lambda **_: (0.001, 0.002))

    collect(make_settings())

    generation = next(b for kind, b in recorded_trace.events if kind == "generation-create")
    assert generation["model"] == "primary"
    assert generation["output"] == "The answer"
    assert generation["usage"] == {
        "unit": "TOKENS", "input": 12, "output": 3, "total": 15, "totalCost": pytest.approx(0.003)
    }
    assert generation["metadata"] == {"finish_reason": "stop"}


def test_a_whole_reply_records_its_tool_calls(
    monkeypatch: pytest.MonkeyPatch, recorded_trace: RecordingSender
) -> None:
    """An agent step that only asks for a tool still shows up in the trace."""
    call = SimpleNamespace(
        id="1", function=SimpleNamespace(name="search_policy", arguments='{"query": "x"}')
    )
    reply = SimpleNamespace(
        choices=[
            SimpleNamespace(
                finish_reason="tool_calls",
                message=SimpleNamespace(content=None, tool_calls=[call]),
            )
        ],
        usage=None,
    )
    fake_provider(monkeypatch, reply)

    asyncio.run(gateway.complete_with_tools(MESSAGES, [{"type": "function"}], make_settings()))

    generation = next(b for kind, b in recorded_trace.events if kind == "generation-create")
    assert generation["output"]["tool_calls"] == [
        {"name": "search_policy", "arguments": '{"query": "x"}'}
    ]


def test_an_unpriced_model_does_not_break_the_call(monkeypatch: pytest.MonkeyPatch) -> None:
    def unknown(**_: object) -> tuple[float, float]:
        raise ValueError("model not found")

    monkeypatch.setattr(gateway.litellm, "cost_per_token", unknown)

    assert gateway.estimate_cost("mystery", 10, 5) is None
    assert gateway.estimate_cost("mystery", None, 5) is None
