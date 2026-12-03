"""Fill a PolicySummary from one document: search it, ask the model once, then check the reply.

Model output is never trusted. It must parse, match the schema, and cite only pages that
were really shown to it. If not, the model is told what was wrong and asked once more.
"""

import logging
import uuid

from pydantic import ValidationError
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import Settings
from app.ingestion.schemas import PolicySummary
from app.llm import gateway
from app.rag import prompts, retriever
from app.rag.retriever import RetrievedChunk

# Each question finds the part of a policy where one kind of fact is stated.
EXTRACTION_QUERIES = (
    "policy number, policy schedule and the name of the insurer or company",
    "sum insured and coverage limit",
    "waiting period in months before cover starts",
    "pre-existing diseases and specific illnesses waiting period",
    "list of exclusions: what is not covered",
)
CHUNKS_PER_QUERY = 6
# A full summary lists dozens of exclusions, and some models also spend tokens thinking.
# The usual chat limit would cut the JSON off, and a cut-off reply cannot be used.
EXTRACTION_MAX_OUTPUT_TOKENS = 16384
# A ceiling on the prompt size, so one extraction fits the free tier's token limits.
MAX_EXCERPTS = 20
# The first reply and one correction. More tries would spend quota on a model that is
# not getting it right.
MODEL_ATTEMPTS = 2
# Enough to say what is wrong; a long error text would only waste tokens.
MAX_FEEDBACK_CHARACTERS = 1500

logger = logging.getLogger(__name__)


class ExtractionError(RuntimeError):
    """The model's replies stayed unusable. Waiting for the daily limit is not this error."""


async def gather_excerpts(
    database: AsyncSession, document_id: uuid.UUID, settings: Settings
) -> list[RetrievedChunk]:
    """Find the chunks most likely to state the facts, in document order.

    Results are taken from each search in turn, so one broad topic such as exclusions
    cannot push out the chunks that state the policy number.
    """
    rankings = [
        # One session runs one query at a time, so the searches are sequential.
        await retriever.retrieve(database, document_id, query, settings, CHUNKS_PER_QUERY)
        for query in EXTRACTION_QUERIES
    ]
    chosen: dict[int, RetrievedChunk] = {}
    for position in range(CHUNKS_PER_QUERY):
        for ranking in rankings:
            if position < len(ranking) and len(chosen) < MAX_EXCERPTS:
                chosen.setdefault(ranking[position].chunk_index, ranking[position])
    return sorted(chosen.values(), key=lambda chunk: chunk.chunk_index)


def pages_shown(chunks: list[RetrievedChunk]) -> set[int]:
    """Return every page number that appears in the excerpts."""
    return {page for chunk in chunks for page in range(chunk.page_start, chunk.page_end + 1)}


def find_page_problems(summary: PolicySummary, shown_pages: set[int]) -> list[str]:
    """List the facts that cite a page the model was never shown: it made that page up."""
    cited = [
        (f"waiting period '{period.condition}'", period.page) for period in summary.waiting_periods
    ] + [(f"exclusion '{exclusion.title}'", exclusion.page) for exclusion in summary.exclusions]
    available = ", ".join(str(page) for page in sorted(shown_pages))
    return [
        f"{name} cites page {page}, which is not in the excerpts (pages shown: {available})."
        for name, page in cited
        if page not in shown_pages
    ]


def describe_validation_error(error: ValidationError) -> list[str]:
    """Turn a Pydantic error into short lines a model can act on, without echoing its input."""
    lines = [
        f"{'.'.join(str(step) for step in problem['loc']) or 'reply'}: {problem['msg']}"
        for problem in error.errors(include_url=False, include_context=False, include_input=False)
    ]
    return [line[:MAX_FEEDBACK_CHARACTERS] for line in lines[:10]]


async def extract_summary(
    database: AsyncSession, document_id: uuid.UUID, settings: Settings
) -> PolicySummary:
    """Return the validated summary of one document.

    Raises ExtractionError if the model's replies stay unusable. The gateway's errors
    pass through unchanged: LLMQuotaExhaustedError means "try again later", not "failed".
    """
    excerpts = await gather_excerpts(database, document_id, settings)
    if not excerpts:
        raise ExtractionError("The document has no searchable text.")
    # Return the database connection now: the model may take many seconds to reply.
    await database.commit()

    shown_pages = pages_shown(excerpts)
    messages: gateway.Messages = prompts.build_extraction_messages(excerpts)
    problems: list[str] = []
    for attempt in range(1, MODEL_ATTEMPTS + 1):
        reply = await gateway.complete_json(
            messages, settings, PolicySummary, EXTRACTION_MAX_OUTPUT_TOKENS
        )
        try:
            summary = PolicySummary.model_validate_json(reply)
        except ValidationError as error:
            problems = describe_validation_error(error)
        else:
            problems = find_page_problems(summary, shown_pages)
            if not problems:
                return summary
        # Counts only: the reply and the problems quote the policy.
        logger.warning(
            "extraction reply rejected",
            extra={
                "document_id": str(document_id),
                "prompt_version": prompts.EXTRACTION_PROMPT_VERSION,
                "attempt": attempt,
                "problem_count": len(problems),
            },
        )
        messages = [
            *messages,
            {"role": "assistant", "content": reply},
            prompts.build_correction_message(problems),
        ]
    raise ExtractionError(f"The model's replies were not valid after {MODEL_ATTEMPTS} tries.")
