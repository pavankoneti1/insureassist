"""Async connection to Redis."""
from functools import lru_cache

from redis.asyncio import Redis

from app.core.config import get_settings

TIMEOUT_SECONDS = 5
# Redis helps with speed (limits, cache, chat memory) but is never worth a slow answer. Those
# optional uses give up after this long and carry on without it.
OPTIONAL_TIMEOUT_SECONDS = 1.0


@lru_cache
def get_redis() -> Redis:
    """Return the one Redis client for this process. It manages its own connection pool."""
    return Redis.from_url(
        get_settings().redis_url.get_secret_value(),
        socket_connect_timeout=TIMEOUT_SECONDS,
        socket_timeout=TIMEOUT_SECONDS,
    )


async def ping_redis() -> None:
    """Send PING. Raises if Redis cannot be reached."""
    await get_redis().ping()


async def close_redis() -> None:
    """Close connections on shutdown, if a client was ever created."""
    if get_redis.cache_info().currsize:
        await get_redis().aclose()
        get_redis.cache_clear()
