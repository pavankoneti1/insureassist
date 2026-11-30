"""Developer tool: ask one policy a question and see the answer with its sources.

Run:  docker compose exec api python -m app.rag.ask_cli "your question"
"""
import argparse
import asyncio

from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import get_settings
from app.core.logging import configure_logging
from app.db import session
from app.llm import gateway
from app.rag import pipeline, prompts
from app.rag.search_cli import find_document


def format_check(result: pipeline.AnswerCheck) -> str:
    """List the sources, followed by any warning."""
    lines = [
        f"[{c.number}] {c.filename}, page {prompts.format_pages(c.page_start, c.page_end)}"
        f" | {c.section_heading or '(no heading)'}"
        for c in result.citations
    ]
    if lines:
        lines.insert(0, "Sources:")
    if result.warning:
        lines.append(f"WARNING: {result.warning}")
    return "\n".join(lines)


async def ask(question: str, filename: str | None) -> None:
    """Print the answer as it arrives, then its sources."""
    try:
        async with AsyncSession(session.get_engine()) as database:
            document_id = await find_document(database, filename)
            async for item in pipeline.stream_answer(
                database, document_id, question, get_settings()
            ):
                if isinstance(item, str):
                    print(item, end="", flush=True)
                else:
                    print(f"\n\n{format_check(item)}".rstrip())
    finally:
        await session.close_engine()


def main(arguments: list[str] | None = None) -> None:
    """Read the command line and ask."""
    parser = argparse.ArgumentParser(description="Ask one policy a question.")
    parser.add_argument("question")
    parser.add_argument("--document", help="file name of the policy")
    options = parser.parse_args(arguments)
    # Only problems are logged here, so the answer stays readable.
    configure_logging("WARNING")
    try:
        asyncio.run(ask(options.question, options.document))
    except (
        LookupError,
        ValueError,
        gateway.LLMUnavailableError,
        gateway.LLMInterruptedError,
    ) as error:
        parser.exit(1, f"\n{error}\n")


if __name__ == "__main__":
    main()
