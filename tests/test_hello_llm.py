"""Unit tests for scripts/hello_llm.py. The LLM is faked, so no network or API key is used."""
from types import SimpleNamespace

import hello_llm
import pytest


def make_response(text: str) -> SimpleNamespace:
    """Build the smallest object that looks like a LiteLLM completion response."""
    return SimpleNamespace(
        usage=SimpleNamespace(prompt_tokens=11, completion_tokens=7),
        choices=[SimpleNamespace(message=SimpleNamespace(content=text))],
    )


def test_ask_returns_reply_and_reports_tokens(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """ask() returns the model's text and prints the model name and token counts."""
    calls: list[dict] = []

    def fake_completion(**kwargs: object) -> SimpleNamespace:
        """Record the request instead of calling a provider."""
        calls.append(kwargs)
        return make_response("A waiting period is a delay before cover starts.")

    monkeypatch.setattr(hello_llm, "completion", fake_completion)

    reply = hello_llm.ask("test/model")

    assert reply == "A waiting period is a delay before cover starts."
    assert calls[0]["model"] == "test/model"
    assert calls[0]["timeout"] == 30
    output = capsys.readouterr().out
    assert "[test/model]" in output
    assert "in=11 out=7 tokens" in output


def test_ask_lets_provider_errors_reach_the_caller(monkeypatch: pytest.MonkeyPatch) -> None:
    """The fallback only works if ask() does not swallow provider errors."""

    def failing_completion(**kwargs: object) -> SimpleNamespace:
        """Simulate a provider that is down or rate-limited."""
        raise RuntimeError("provider down")

    monkeypatch.setattr(hello_llm, "completion", failing_completion)

    with pytest.raises(RuntimeError, match="provider down"):
        hello_llm.ask("test/model")
