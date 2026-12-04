"""Question to grounded answer: retrieve, prompt the model, then check its citations."""
import logging
import re
import uuid
from collections.abc import AsyncIterator
from dataclasses import dataclass

from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import Settings
from app.llm import gateway
from app.observability import tracing
from app.rag import prompts, retriever, rewriter
from app.rag.history import Turn

# Matches [1] and [1, 2].
CITATION = re.compile(r"\[\s*(\d+(?:\s*,\s*\d+)*)\s*\]")
NO_SOURCE_WARNING = "This answer has no verifiable source. Please check your policy document."
UNKNOWN_SOURCE_WARNING = (
    "This answer refers to a source that does not exist. Please check your policy document."
)

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class Citation:
    """The source behind one [n] in an answer."""

    number: int
    filename: str
    page_start: int
    page_end: int
    section_heading: str | None
    content: str


@dataclass(frozen=True)
class AnswerCheck:
    """What could be verified about a finished answer."""

    citations: list[Citation]
    invalid_numbers: list[int]
    not_found: bool
    # None when there is nothing to warn the user about.
    warning: str | None


def cited_numbers(answer: str) -> list[int]:
    """Return the excerpt numbers an answer cites, in order of first appearance."""
    numbers = [
        int(number) for group in CITATION.findall(answer) for number in group.split(",")
    ]
    return list(dict.fromkeys(numbers))


def is_not_found(answer: str) -> bool:
    """Say whether the answer is the agreed "not found" sentence and nothing more."""

    def simplify(text: str) -> str:
        """Ignore case, quotes and the final full stop."""
        return text.strip().strip("\"'").rstrip(".").casefold()

    return simplify(answer) == simplify(prompts.NOT_FOUND_REPLY)


def check_answer(answer: str, chunks: list[retriever.RetrievedChunk]) -> AnswerCheck:
    """Turn valid citation numbers into sources and flag anything unverifiable.

    This proves that a cited source exists, not that it supports the statement.
    """
    numbers = cited_numbers(answer)
    citations = [
        Citation(
            number=number,
            filename=chunk.filename,
            page_start=chunk.page_start,
            page_end=chunk.page_end,
            section_heading=chunk.section_heading,
            content=chunk.content,
        )
        for number in numbers
        if 1 <= number <= len(chunks)
        for chunk in [chunks[number - 1]]
    ]
    invalid = [number for number in numbers if not 1 <= number <= len(chunks)]
    not_found = is_not_found(answer)
    warning = None
    if invalid:
        warning = UNKNOWN_SOURCE_WARNING
    elif not citations and not not_found:
        warning = NO_SOURCE_WARNING
    return AnswerCheck(citations, invalid, not_found, warning)


async def retrieve_context(
    database: AsyncSession,
    document_id: uuid.UUID,
    question: str,
    settings: Settings,
    turns: list[Turn] | None = None,
    top_k: int = retriever.DEFAULT_TOP_K,
) -> tuple[str, list[retriever.RetrievedChunk]]:
    """Clean the question, complete it from earlier turns, and find its excerpts.

    Returns the standalone question and the excerpts. Raises ValueError for a bad question.
    """
    question = retriever.clean_question(question)
    with tracing.current_trace().span(
        "rewrite_question", {"question": question, "earlier_turns": len(turns or [])}
    ) as span:
        standalone = await rewriter.rewrite_question(question, turns or [], settings)
        span.output = {"standalone": standalone, "changed": standalone != question}
    chunks = await retriever.retrieve(database, document_id, standalone, settings, top_k)
    # Return the database connection now: the model may take many seconds to reply.
    await database.commit()
    return standalone, chunks


async def generate_reply(
    standalone: str, chunks: list[retriever.RetrievedChunk], settings: Settings
) -> AsyncIterator[str]:
    """Yield the answer text piece by piece, written only from the excerpts."""
    if chunks:
        messages = prompts.build_messages(standalone, chunks)
        async for text in gateway.stream_reply(messages, settings):
            yield text
    else:
        # Without excerpts the model could only guess, so it is not asked.
        yield prompts.NOT_FOUND_REPLY


async def stream_answer(
    database: AsyncSession,
    document_id: uuid.UUID,
    question: str,
    settings: Settings,
    turns: list[Turn] | None = None,
) -> AsyncIterator[str | AnswerCheck]:
    """Yield the answer text piece by piece, then one AnswerCheck.

    Earlier turns are used to complete follow-up questions. Raises ValueError for a bad
    question, and the gateway's errors if the model fails.
    """
    question = retriever.clean_question(question)
    standalone, chunks = await retrieve_context(database, document_id, question, settings, turns)

    pieces: list[str] = []
    async for text in generate_reply(standalone, chunks, settings):
        pieces.append(text)
        yield text

    result = check_answer("".join(pieces), chunks)
    # Numbers only, so the log shows what happened without storing questions or answers.
    logger.info(
        "answer checked",
        extra={
            "document_id": str(document_id),
            "prompt_version": prompts.PROMPT_VERSION,
            "rewritten": standalone != question,
            "retrieved_chunks": [chunk.chunk_index for chunk in chunks],
            "cited": [citation.number for citation in result.citations],
            "invalid_citations": result.invalid_numbers,
            "not_found": result.not_found,
        },
    )
    yield result


@dataclass(frozen=True)
class AnsweredQuestion:
    """A finished answer together with the excerpts it was written from."""

    answer: str
    chunks: list[retriever.RetrievedChunk]
    check: AnswerCheck


async def answer_with_context(
    database: AsyncSession,
    document_id: uuid.UUID,
    question: str,
    settings: Settings,
    top_k: int = retriever.DEFAULT_TOP_K,
) -> AnsweredQuestion:
    """Answer one stand-alone question without streaming and return what it was based on.

    Used by the evaluation runner, which must score the excerpts as well as the answer.
    """
    standalone, chunks = await retrieve_context(
        database, document_id, question, settings, top_k=top_k
    )
    answer = "".join([text async for text in generate_reply(standalone, chunks, settings)])
    return AnsweredQuestion(answer, chunks, check_answer(answer, chunks))
