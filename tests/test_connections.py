"""Tests for the database and Redis connection helpers. No server is contacted."""
import asyncio
from collections.abc import Iterator
from contextlib import asynccontextmanager
from unittest.mock import AsyncMock, MagicMock

import pytest
from fastapi.testclient import TestClient

from app.core import redis_client
from app.core.config import get_settings
from app.db import session
from app.main import create_app


@pytest.fixture(autouse=True)
def fresh_clients(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Use test addresses and make sure no cached client leaks between tests."""
    monkeypatch.setenv("DATABASE_URL", "postgresql+asyncpg://tester:pw@db.test:5432/testdb")
    monkeypatch.setenv("REDIS_URL", "redis://cache.test:6379/1")
    caches = (get_settings, session.get_engine, redis_client.get_redis)
    for cached in caches:
        cached.cache_clear()
    yield
    for cached in caches:
        cached.cache_clear()


def test_engine_uses_the_configured_url_and_is_reused() -> None:
    """One engine per process, built from DATABASE_URL."""
    engine = session.get_engine()

    assert engine.url.host == "db.test"
    assert engine.url.database == "testdb"
    assert session.get_engine() is engine


def test_redis_client_uses_the_configured_url_and_timeouts() -> None:
    """One client per process, built from REDIS_URL, with timeouts set."""
    client = redis_client.get_redis()
    options = client.connection_pool.connection_kwargs

    assert options["host"] == "cache.test"
    assert options["db"] == 1
    assert options["socket_timeout"] == redis_client.TIMEOUT_SECONDS
    assert redis_client.get_redis() is client


def test_ping_database_runs_select_1(monkeypatch: pytest.MonkeyPatch) -> None:
    """The database ping sends SELECT 1."""
    connection = AsyncMock()

    @asynccontextmanager
    async def connect() -> Iterator[AsyncMock]:
        """Hand out the fake connection."""
        yield connection

    engine = MagicMock(connect=connect)
    monkeypatch.setattr(session, "get_engine", lambda: engine)

    asyncio.run(session.ping_database())

    assert str(connection.execute.await_args.args[0]) == "SELECT 1"


def test_ping_redis_sends_ping(monkeypatch: pytest.MonkeyPatch) -> None:
    """The Redis ping calls PING."""
    client = AsyncMock()
    monkeypatch.setattr(redis_client, "get_redis", lambda: client)

    asyncio.run(redis_client.ping_redis())

    client.ping.assert_awaited_once()


def test_close_does_nothing_when_nothing_was_opened() -> None:
    """Shutting down an unused app must not create clients."""
    asyncio.run(session.close_engine())
    asyncio.run(redis_client.close_redis())

    assert session.get_engine.cache_info().currsize == 0
    assert redis_client.get_redis.cache_info().currsize == 0


def test_close_forgets_opened_clients() -> None:
    """After closing, the cached clients are dropped."""
    session.get_engine()
    redis_client.get_redis()

    asyncio.run(session.close_engine())
    asyncio.run(redis_client.close_redis())

    assert session.get_engine.cache_info().currsize == 0
    assert redis_client.get_redis.cache_info().currsize == 0


def test_app_shutdown_closes_connections(monkeypatch: pytest.MonkeyPatch) -> None:
    """The lifespan handler closes both on shutdown."""
    close_engine, close_redis = AsyncMock(), AsyncMock()
    monkeypatch.setattr(session, "close_engine", close_engine)
    monkeypatch.setattr(redis_client, "close_redis", close_redis)

    with TestClient(create_app()):
        close_engine.assert_not_awaited()

    close_engine.assert_awaited_once()
    close_redis.assert_awaited_once()


def test_connection_urls_are_hidden_when_settings_are_printed() -> None:
    """The password never shows up in logs of the settings object."""
    assert "pw@db.test" not in repr(get_settings())
