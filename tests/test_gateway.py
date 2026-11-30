"""Tests for the LLM gateway. Providers are faked: no keys, network or quota are used."""
import asyncio
import logging
from collections.abc import AsyncIterator
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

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
