"""A separate database for experiments that change how documents are stored.

Changing the chunk size means cutting and embedding every document again. That must never
touch the real data, so the experiments use their own database, on the same Postgres server.
Its documents are copies of the real ones: the same stored PDFs, new rows and new chunks.
"""

import asyncio
import os
import subprocess
import sys
import uuid
from pathlib import Path

from sqlalchemy import func, select, text
from sqlalchemy.ext.asyncio import AsyncSession, create_async_engine

from app.core.config import get_settings
from app.db import session
from app.db.models import Chunk, Document, DocumentStatus
from app.ingestion import chunker, tasks
from evals.golden import load_golden_set

EVAL_DATABASE_NAME = "insureassist_eval"
JOB_ID = "eval-database"
PROJECT_ROOT = Path(__file__).parent.parent


def database_url(name: str) -> str:
    """Return the current database URL with another database name."""
    current = get_settings().database_url.get_secret_value()
    return current.rsplit("/", 1)[0] + "/" + name


def use_eval_database() -> None:
    """Point this process at the experiment database. Call before any connection is made."""
    os.environ["DATABASE_URL"] = database_url(EVAL_DATABASE_NAME)
    get_settings.cache_clear()
    session.get_engine.cache_clear()


async def create_if_missing() -> None:
    """Create the experiment database if it does not exist yet."""
    # CREATE DATABASE cannot run inside a transaction, hence AUTOCOMMIT.
    engine = create_async_engine(database_url("postgres"), isolation_level="AUTOCOMMIT")
    try:
        async with engine.connect() as connection:
            exists = await connection.scalar(
                text("SELECT 1 FROM pg_database WHERE datname = :name"),
                {"name": EVAL_DATABASE_NAME},
            )
            if not exists:
                await connection.execute(text(f'CREATE DATABASE "{EVAL_DATABASE_NAME}"'))
    finally:
        await engine.dispose()


async def copy_documents(filenames: set[str]) -> list[tuple[str, str]]:
    """Read (filename, file_hash) of the real documents the experiment needs."""
    engine = create_async_engine(get_settings().database_url.get_secret_value())
    try:
        async with AsyncSession(engine) as database:
            rows = await database.execute(
                select(Document.filename, Document.file_hash).where(
                    Document.filename.in_(filenames), Document.status == DocumentStatus.READY
                )
            )
            found = [(filename, file_hash) for filename, file_hash in rows]
    finally:
        await engine.dispose()
    missing = filenames - {filename for filename, _ in found}
    if missing:
        raise SystemExit(f"These documents are not uploaded and ready: {sorted(missing)}")
    return found


def migrate() -> None:
    """Bring the experiment database's tables up to date, using the project's migrations."""
    subprocess.run(  # noqa: S603 - fixed command, no user input
        [sys.executable, "-m", "alembic", "upgrade", "head"],
        cwd=PROJECT_ROOT,
        env=os.environ,
        check=True,
    )


async def ingest_copies(documents: list[tuple[str, str]], max_tokens: int) -> dict[str, int]:
    """Store each document in the experiment database and cut it into chunks of this size.

    Returns the number of chunks per filename. Running again replaces the chunks.
    """
    counts: dict[str, int] = {}
    try:
        async with AsyncSession(session.get_engine()) as database:
            for filename, file_hash in documents:
                document = await database.scalar(
                    select(Document).where(Document.file_hash == file_hash)
                )
                if document is None:
                    document = Document(id=uuid.uuid4(), filename=filename, file_hash=file_hash)
                    database.add(document)
                # Read before the commit: committing expires the object, and async code cannot
                # reload it lazily.
                document_id = document.id
                # Back to "queued", so ingestion will claim it even if it was ready before.
                document.status = DocumentStatus.QUEUED
                await database.commit()
                await tasks.ingest(database, document_id, JOB_ID, max_tokens)
                counts[filename] = await count_chunks(database, document_id)
    finally:
        await session.close_engine()
    return counts


async def count_chunks(database: AsyncSession, document_id: uuid.UUID) -> int:
    """Count a document's chunks."""
    return await database.scalar(
        select(func.count()).select_from(Chunk).where(Chunk.document_id == document_id)
    ) or 0


def build(max_tokens: int = chunker.MAX_TOKENS) -> dict[str, int]:
    """Create the experiment database, fill it with chunked copies, and report chunk counts."""
    filenames = {question.document for question in load_golden_set()}
    asyncio.run(create_if_missing())
    documents = asyncio.run(copy_documents(filenames))
    use_eval_database()
    migrate()
    return asyncio.run(ingest_copies(documents, max_tokens))
