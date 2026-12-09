"""Tests that slow Redis, a stuck database or a slow claim check cannot stall a request."""
import asyncio
import time
import uuid
from unittest.mock import AsyncMock, MagicMock

import pytest
from fastapi.testclient import TestClient

from app.agent import triage
from app.core import rate_limit, redis_client
from app.core.config import Settings, get_settings
from app.db import session
from app.db.models import Document, DocumentStatus
from app.main import create_app
from app.rag import history, semantic_cache

DOCUMENT_ID = uuid.uuid4()
SESSION_ID = uuid.uuid4()
SETTINGS = Settings(_env_file=None)
# Long enough to prove the wait was cut short, short enough to keep the tests quick.
SHORT_TIMEOUT = 0.05
HANG_SECONDS = 5


class HangingRedis:
    """A Redis that never answers, like a host that silently drops packets."""

    async def lrange(self, *_: object) -> list:
        await asyncio.sleep(HANG_SECONDS)
        return []

    def pipeline(self, transaction: bool = True) -> "HangingRedis":
        return self

    async def __aenter__(self) -> "HangingRedis":
        return self

    async def __aexit__(self, *exc_info: object) -> None:
        return None

    def incr(self, *_: object) -> None:
        return None

    def rpush(self, *_: object) -> None:
        return None

    def ltrim(self, *_: object) -> None:
        return None

    def expire(self, *_: object, **__: object) -> None:
        return None

    async def execute(self) -> list:
        await asyncio.sleep(HANG_SECONDS)
        return []


@pytest.fixture
def hanging_redis(monkeypatch: pytest.MonkeyPatch) -> HangingRedis:
    """Every Redis user sees a hanging server, with a short give-up time."""
    redis = HangingRedis()
    monkeypatch.setattr(redis_client, "get_redis", lambda: redis)
    monkeypatch.setattr(redis_client, "OPTIONAL_TIMEOUT_SECONDS", SHORT_TIMEOUT)
    return redis


def took_less_than_the_hang(started: float) -> bool:
    """Say whether the call returned long before the fake server would have answered."""
    return time.perf_counter() - started < HANG_SECONDS / 2


def test_rate_limiter_gives_up_on_a_hanging_redis(hanging_redis: HangingRedis) -> None:
    """The limiter lets the call through quickly instead of waiting on Redis."""
    started = time.perf_counter()

    result = asyncio.run(
        rate_limit.check_rate_limit(hanging_redis, "me", "llm", 1, now_seconds=0.0)
    )

    assert result.allowed
    assert took_less_than_the_hang(started)


def test_cache_lookup_gives_up_on_a_hanging_redis(hanging_redis: HangingRedis) -> None:
    """A stuck Redis is a cache miss, not a stalled question."""
    started = time.perf_counter()

    hit = asyncio.run(semantic_cache.lookup(DOCUMENT_ID, "q?", [1.0, 0.0], SETTINGS))

    assert hit is None
    assert took_less_than_the_hang(started)


def test_cache_store_gives_up_on_a_hanging_redis(hanging_redis: HangingRedis) -> None:
    """Saving an answer to a stuck Redis returns quickly and raises nothing."""
    started = time.perf_counter()

    asyncio.run(semantic_cache.store(DOCUMENT_ID, "q?", [1.0], "a [1]", {}, SETTINGS))

    assert took_less_than_the_hang(started)


def test_history_gives_up_on_a_hanging_redis(hanging_redis: HangingRedis) -> None:
    """Chat memory is a convenience: no memory is better than a slow chat."""
    started = time.perf_counter()

    turns = asyncio.run(history.load_turns(SESSION_ID, DOCUMENT_ID))
    asyncio.run(history.save_turn(SESSION_ID, DOCUMENT_ID, history.Turn("q", "a")))

    assert turns == []
    assert took_less_than_the_hang(started)


def test_database_statements_have_a_time_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    """The engine tells Postgres to stop any statement that runs too long."""
    captured: dict = {}
    monkeypatch.setattr(
        session, "create_async_engine", lambda *args, **options: captured.update(options)
    )
    monkeypatch.setattr(
        session, "get_settings", lambda: Settings(_env_file=None, db_statement_timeout_seconds=7)
    )
    session.get_engine.cache_clear()
    try:
        session.get_engine()
    finally:
        session.get_engine.cache_clear()

    assert captured["connect_args"]["server_settings"] == {"statement_timeout": "7000"}


def triage_client(timeout_seconds: float) -> TestClient:
    """An app whose database holds one ready document."""
    database = MagicMock()
    database.get = AsyncMock(return_value=Document(status=DocumentStatus.READY))
    application = create_app()
    application.dependency_overrides[session.get_session] = lambda: database
    application.dependency_overrides[get_settings] = lambda: Settings(
        _env_file=None, triage_timeout_seconds=timeout_seconds
    )
    return TestClient(application)


def post_incident(client: TestClient) -> object:
    """Ask for a claim check."""
    return client.post(
        "/claims/triage",
        json={"document_id": str(DOCUMENT_ID), "incident": "Hospital stay after a fall."},
    )


def test_a_slow_claim_check_answers_504(monkeypatch: pytest.MonkeyPatch) -> None:
    """A check that outlasts its deadline ends with a clear message, not a hang."""

    async def too_slow(*_: object) -> None:
        await asyncio.sleep(HANG_SECONDS)

    monkeypatch.setattr(triage, "triage_claim", too_slow)
    started = time.perf_counter()

    response = post_incident(triage_client(SHORT_TIMEOUT))

    assert response.status_code == 504
    assert "took too long" in response.json()["detail"]
    assert took_less_than_the_hang(started)


def test_a_fast_claim_check_is_not_affected(monkeypatch: pytest.MonkeyPatch) -> None:
    """Within its deadline the result comes back as usual."""
    result = triage.TriageResult(
        decision="needs_review",
        reasoning="r",
        cited_clauses=[],
        tool_calls=[],
        steps_used=1,
        warning=None,
    )
    monkeypatch.setattr(triage, "triage_claim", AsyncMock(return_value=result))

    response = post_incident(triage_client(5))

    assert response.status_code == 200
    assert response.json()["decision"] == "needs_review"
