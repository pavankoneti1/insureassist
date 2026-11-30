"""Developer tool: show which chunks a question retrieves.

Run:  docker compose exec api python -m app.rag.search_cli "your question"
"""
import argparse
import asyncio
import uuid

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import get_settings
from app.db import session
from app.db.models import Document, DocumentStatus
from app.rag import retriever

PREVIEW_CHARACTERS = 300


async def find_document(database: AsyncSession, filename: str | None) -> uuid.UUID:
    """Pick the ready document with this name, or the only ready one if no name is given."""
    statement = select(Document.id, Document.filename).where(
        Document.status == DocumentStatus.READY
    )
    if filename:
        statement = statement.where(Document.filename == filename)
    matches = (await database.execute(statement.order_by(Document.filename))).all()
    if len(matches) == 1:
        return matches[0].id
    if not matches:
        raise LookupError("No ready document found.")
    names = ", ".join(match.filename for match in matches)
    raise LookupError(f"Choose one with --document: {names}")


def format_result(rank: int, result: retriever.RetrievedChunk) -> str:
    """Describe one result in a few lines."""
    preview = " ".join(result.content.split())[:PREVIEW_CHARACTERS]
    return (
        f"{rank}. chunk {result.chunk_index} | pages {result.page_start}-{result.page_end} "
        f"| score {result.score:.3f}\n   {result.section_heading or '(no heading)'}\n   {preview}"
    )


async def search(question: str, filename: str | None, top_k: int) -> list[str]:
    """Run one search and return printable results."""
    try:
        async with AsyncSession(session.get_engine()) as database:
            document_id = await find_document(database, filename)
            results = await retriever.retrieve(
                database, document_id, question, get_settings().embedding_model_dir, top_k
            )
        return [format_result(rank, result) for rank, result in enumerate(results, start=1)]
    finally:
        await session.close_engine()


def main(arguments: list[str] | None = None) -> None:
    """Read the command line and print the results."""
    parser = argparse.ArgumentParser(description="Search one policy.")
    parser.add_argument("question")
    parser.add_argument("--document", help="file name of the policy")
    parser.add_argument("--top-k", type=int, default=retriever.DEFAULT_TOP_K)
    options = parser.parse_args(arguments)
    try:
        lines = asyncio.run(search(options.question, options.document, options.top_k))
    except (LookupError, ValueError) as error:
        parser.error(str(error))
    print("\n\n".join(lines) or "No results.")


if __name__ == "__main__":
    main()
