"""Tests for the /health endpoint. Postgres and Redis are faked, so Docker is not needed."""
import asyncio
from collections.abc import Awaitable, Callable

import pytest
from fastapi.testclient import TestClient

from app.api import health
from app.core import redis_client
from app.db import session
from app.main import create_app


async def reachable() -> None:
    """A ping that succeeds."""


async def unreachable() -> None:
    """A ping that fails the way a stopped service does."""
    raise ConnectionError("refused")


async def hanging() -> None:
    """A ping that never answers in time."""
    await asyncio.sleep(1)


def fake_services(
    monkeypatch: pytest.MonkeyPatch,
    database: Callable[[], Awaitable[None]],
    redis: Callable[[], Awaitable[None]],
) -> None:
    """Replace both real pings."""
    monkeypatch.setattr(session, "ping_database", database)
    monkeypatch.setattr(redis_client, "ping_redis", redis)


def test_health_returns_200_when_everything_is_up(monkeypatch: pytest.MonkeyPatch) -> None:
    """Both services answering means 200."""
    fake_services(monkeypatch, reachable, reachable)

    response = TestClient(create_app()).get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok", "database": "up", "redis": "up"}


@pytest.mark.parametrize(
    ("database", "redis", "expected_database", "expected_redis"),
    [
        (unreachable, reachable, "down", "up"),
        (reachable, unreachable, "up", "down"),
        (unreachable, unreachable, "down", "down"),
    ],
)
def test_health_returns_503_when_a_service_is_down(
    monkeypatch: pytest.MonkeyPatch,
    database: Callable[[], Awaitable[None]],
    redis: Callable[[], Awaitable[None]],
    expected_database: str,
    expected_redis: str,
) -> None:
    """Any failing service means 503, and the reply names it."""
    fake_services(monkeypatch, database, redis)

    response = TestClient(create_app()).get("/health")

    assert response.status_code == 503
    assert response.json() == {
        "status": "unavailable",
        "database": expected_database,
        "redis": expected_redis,
    }


def test_slow_service_counts_as_down(monkeypatch: pytest.MonkeyPatch) -> None:
    """A hanging service must not hang /health."""
    monkeypatch.setattr(health, "CHECK_TIMEOUT_SECONDS", 0.05)

    assert asyncio.run(health.check_service("database", hanging)) == "down"


def test_failure_log_does_not_include_connection_details(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Only the error type is logged, because messages may contain passwords."""

    async def leaky() -> None:
        """Fail with a message that holds a secret."""
        raise ConnectionError("postgresql://user:topsecret@host")

    asyncio.run(health.check_service("database", leaky))

    assert "ConnectionError" in caplog.text
    assert "topsecret" not in caplog.text


def test_health_rejects_writes() -> None:
    """/health is read-only."""
    response = TestClient(create_app()).post("/health")

    assert response.status_code == 405
