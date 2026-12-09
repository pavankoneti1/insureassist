"""Shared test setup."""

import pytest

from app.core import rate_limit
from app.observability import tracing


class AlwaysAllowRedis:
    """A stand-in for Redis that lets every call through, so tests never need a server."""

    def pipeline(self, transaction: bool = True) -> "AlwaysAllowRedis":
        """Return itself as the pipeline."""
        return self

    async def __aenter__(self) -> "AlwaysAllowRedis":
        return self

    async def __aexit__(self, *exc_info: object) -> None:
        return None

    def incr(self, key: str) -> None:
        """Ignore the count."""

    def expire(self, key: str, seconds: int, nx: bool = False) -> None:
        """Ignore the expiry."""

    async def execute(self) -> list[int]:
        """Report a count of one, far below any limit."""
        return [1, True]


@pytest.fixture(autouse=True)
def no_real_rate_limit_redis():
    """Keep route tests off a real Redis; rate-limit tests install their own.

    Not built on the monkeypatch fixture: that would be undone after other test files'
    own cleanup fixtures and break their order.
    """
    original = rate_limit.get_redis
    rate_limit.get_redis = AlwaysAllowRedis
    yield
    rate_limit.get_redis = original


@pytest.fixture(autouse=True)
def no_real_tracing():
    """Keep tests from sending traces to a real Langfuse, even if .env holds its keys."""
    tracing.set_sender_for_tests(None)
    yield
    tracing.set_sender_for_tests(None)
    tracing._current.set(None)
