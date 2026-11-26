"""Health endpoint used by people and tools to ask whether the API is working."""
from typing import Literal

from fastapi import APIRouter
from pydantic import BaseModel

router = APIRouter(tags=["health"])


class HealthResponse(BaseModel):
    """Shape of the /health reply."""

    status: Literal["ok"]


@router.get("/health")
async def health() -> HealthResponse:
    """Report that the API process is up.

    It does not check Postgres or Redis yet; those checks arrive with the containers.
    """
    return HealthResponse(status="ok")
