"""Health endpoint used by people and tools to ask whether the API can do its job."""
import asyncio
import logging
from collections.abc import Awaitable, Callable
from typing import Literal

from fastapi import APIRouter, Response, status
from pydantic import BaseModel

from app.core import redis_client
from app.db import session

CHECK_TIMEOUT_SECONDS = 3.0

logger = logging.getLogger(__name__)
router = APIRouter(tags=["health"])

ServiceState = Literal["up", "down"]


class HealthResponse(BaseModel):
    """Shape of the /health reply."""

    status: Literal["ok", "unavailable"]
    database: ServiceState
    redis: ServiceState


async def check_service(name: str, ping: Callable[[], Awaitable[None]]) -> ServiceState:
    """Return "up" if ping succeeds in time, otherwise "down"."""
    try:
        await asyncio.wait_for(ping(), CHECK_TIMEOUT_SECONDS)
    # Any failure means "down"; the health endpoint must answer, not crash.
    except Exception as error:
        # Only the error type is logged: messages can contain connection details.
        logger.warning("%s health check failed: %s", name, type(error).__name__)
        return "down"
    return "up"


@router.get("/health", responses={503: {"model": HealthResponse}})
async def health(response: Response) -> HealthResponse:
    """Check Postgres and Redis. Answers 503 if either one is unreachable."""
    # Run both checks at once so a slow service does not delay the other.
    database_state, redis_state = await asyncio.gather(
        check_service("database", session.ping_database),
        check_service("redis", redis_client.ping_redis),
    )
    is_healthy = database_state == redis_state == "up"
    if not is_healthy:
        response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE
    return HealthResponse(
        status="ok" if is_healthy else "unavailable",
        database=database_state,
        redis=redis_state,
    )
