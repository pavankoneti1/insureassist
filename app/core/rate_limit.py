"""Per-caller request limits kept in Redis (fixed window)."""
import asyncio
import logging
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Annotated

from fastapi import Depends, HTTPException, status
from redis.asyncio import Redis
from redis.exceptions import RedisError

from app.core import redis_client
from app.core.auth import Caller
from app.core.config import Settings, get_settings
from app.core.redis_client import get_redis

WINDOW_SECONDS = 60
KEY_PREFIX = "ratelimit"

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class LimitResult:
    """Whether a call may go ahead, and how long to wait if it may not."""

    allowed: bool
    retry_after_seconds: int = 0


async def check_rate_limit(
    redis: Redis, caller: str, bucket: str, limit: int, now_seconds: float
) -> LimitResult:
    """Count this call in the caller's current one-minute window.

    A fixed window is simple, but a caller can send a double burst across a window edge.
    If Redis is down the call is allowed: limiting must not take the whole API down with it.
    """
    window_start = int(now_seconds // WINDOW_SECONDS)
    key = f"{KEY_PREFIX}:{bucket}:{caller}:{window_start}"
    try:
        # One round trip, and EXPIRE is sent together with INCR so a counter never lives forever.
        async with asyncio.timeout(redis_client.OPTIONAL_TIMEOUT_SECONDS):
            async with redis.pipeline(transaction=True) as pipe:
                pipe.incr(key)
                pipe.expire(key, WINDOW_SECONDS, nx=True)
                count, _ = await pipe.execute()
    except (RedisError, OSError, TimeoutError) as error:
        logger.warning("rate limiter skipped: %s", type(error).__name__)
        return LimitResult(allowed=True)
    if count <= limit:
        return LimitResult(allowed=True)
    retry_after = int((window_start + 1) * WINDOW_SECONDS - now_seconds) + 1
    return LimitResult(allowed=False, retry_after_seconds=retry_after)


def limit_requests(
    bucket: str, limit_of: Callable[[Settings], int]
) -> Callable[..., Awaitable[None]]:
    """Build a route dependency that allows `limit_of(settings)` calls per caller per minute."""

    async def enforce(caller: Caller, settings: Annotated[Settings, Depends(get_settings)]) -> None:
        """Answer 429 with Retry-After once the caller is over the limit."""
        result = await check_rate_limit(
            get_redis(), caller, bucket, limit_of(settings), time.time()
        )
        if not result.allowed:
            raise HTTPException(
                status.HTTP_429_TOO_MANY_REQUESTS,
                "Too many requests. Please wait a moment and try again.",
                headers={"Retry-After": str(result.retry_after_seconds)},
            )

    return enforce


general_limit = limit_requests("general", lambda settings: settings.rate_limit_per_minute)
llm_limit = limit_requests("llm", lambda settings: settings.llm_rate_limit_per_minute)
