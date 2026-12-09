"""FastAPI entry point.  Run:  uvicorn app.main:app --reload"""
import asyncio
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI

from app.api import chat, claims, documents, health
from app.core import redis_client
from app.core.auth import check_startup_settings, require_api_key
from app.core.config import get_settings
from app.core.logging import RequestContextMiddleware, configure_logging
from app.db import session
from app.observability import tracing


@asynccontextmanager
async def lifespan(_: FastAPI) -> AsyncIterator[None]:
    """Close database and Redis connections cleanly when the app stops."""
    yield
    # Sending traces is blocking network work, so it runs in a thread.
    await asyncio.to_thread(tracing.flush)
    await session.close_engine()
    await redis_client.close_redis()


def create_app() -> FastAPI:
    """Build the application and attach its routers."""
    settings = get_settings()
    configure_logging(settings.log_level)
    check_startup_settings(settings)
    # The interactive docs describe every endpoint, so they are hidden in production.
    docs_url = None if settings.environment == "production" else "/docs"
    openapi_url = None if settings.environment == "production" else "/openapi.json"

    application = FastAPI(
        title=settings.app_name,
        docs_url=docs_url,
        redoc_url=None,
        openapi_url=openapi_url,
        lifespan=lifespan,
        # Default deny: every route needs a key unless auth.PUBLIC_PATHS lists it.
        dependencies=[Depends(require_api_key)],
    )
    application.add_middleware(RequestContextMiddleware)
    application.include_router(health.router)
    application.include_router(documents.router)
    application.include_router(chat.router)
    application.include_router(claims.router)
    return application


app = create_app()
