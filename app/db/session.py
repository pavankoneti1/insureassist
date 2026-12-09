"""Async connection to Postgres."""
from collections.abc import AsyncIterator
from functools import lru_cache

from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession, create_async_engine

from app.core.config import get_settings

CONNECT_TIMEOUT_SECONDS = 5


@lru_cache
def get_engine() -> AsyncEngine:
    """Return the one engine for this process. It holds a pool of reusable connections."""
    settings = get_settings()
    return create_async_engine(
        settings.database_url.get_secret_value(),
        # Test a pooled connection before using it, so a database restart does not break requests.
        pool_pre_ping=True,
        connect_args={
            "timeout": CONNECT_TIMEOUT_SECONDS,
            # A stuck query is stopped by Postgres itself instead of holding a connection forever.
            "server_settings": {
                "statement_timeout": str(settings.db_statement_timeout_seconds * 1000)
            },
        },
    )


async def get_session() -> AsyncIterator[AsyncSession]:
    """Give one request its own database session and close it afterwards."""
    # Objects stay readable after commit; reloading them lazily is not possible in async code.
    async with AsyncSession(get_engine(), expire_on_commit=False) as database:
        yield database


async def ping_database() -> None:
    """Run the cheapest possible query. Raises if Postgres cannot be reached."""
    async with get_engine().connect() as connection:
        await connection.execute(text("SELECT 1"))


async def close_engine() -> None:
    """Close pooled connections on shutdown, if an engine was ever created."""
    if get_engine.cache_info().currsize:
        await get_engine().dispose()
        get_engine.cache_clear()
