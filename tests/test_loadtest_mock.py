"""Tests for the pretend model used in load tests."""
import asyncio

import pytest
from fastapi.testclient import TestClient

from app.core import auth
from app.core.config import Settings, get_settings
from app.main import create_app
from app.rag import pipeline, prompts
from loadtest import pretend_model as mock_app


@pytest.fixture(autouse=True)
def instant_model(monkeypatch: pytest.MonkeyPatch) -> None:
    """No waiting in tests."""
    monkeypatch.setattr(mock_app, "THINK_SECONDS", 0)
    monkeypatch.setattr(mock_app, "WORD_SECONDS", 0)
    mock_app.calls_made["model"] = 0


def collect(messages: list[dict[str, str]]) -> str:
    """Run the pretend model and join its pieces."""

    async def run() -> str:
        return "".join([piece async for piece in mock_app.pretend_model(messages, None)])

    return asyncio.run(run())


def test_answer_cites_excerpt_one_so_it_passes_the_citation_check() -> None:
    """A cached answer must be verifiable, or the cache would refuse to store it."""
    answer = collect([{"role": "system", "content": prompts.SYSTEM_PROMPT}])

    check = pipeline.check_answer(
        answer, [pipeline.retriever.RetrievedChunk(None, "p.pdf", 0, 1, 1, None, "text", 1.0)]
    )

    assert check.warning is None
    assert [citation.number for citation in check.citations] == [1]


def test_rewrite_requests_get_the_follow_up_back_unchanged() -> None:
    """The rewriter must receive a usable question, not an answer."""
    messages = prompts.build_rewrite_messages("Can it be reduced?", [])

    assert collect(messages).strip() == "Can it be reduced?"


def test_every_call_is_counted() -> None:
    """The load test reads this count to work out the cache hit rate."""
    collect([{"role": "system", "content": prompts.SYSTEM_PROMPT}])
    collect([{"role": "system", "content": prompts.SYSTEM_PROMPT}])

    assert mock_app.calls_made["model"] == 2


def test_stats_route_needs_the_api_key_like_every_other_route() -> None:
    """The helper route is not an unprotected hole."""
    settings = Settings(_env_file=None, api_key_hashes=auth.hash_api_key("k"))
    application = create_app()
    application.include_router(mock_app.stats_router)
    application.dependency_overrides[get_settings] = lambda: settings
    client = TestClient(application)

    assert client.get("/loadtest/stats").status_code == 401
    assert client.get("/loadtest/stats", headers={auth.API_KEY_HEADER: "k"}).json() == {
        "model": 0
    }
