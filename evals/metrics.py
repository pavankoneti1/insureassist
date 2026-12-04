"""The scores. Everything here is plain arithmetic, so each number can be explained.

- retrieval hit / rank: did search bring back an excerpt from the page that holds the answer?
- faithfulness: what share of the answer's claims do the excerpts support? (judge model)
- relevancy: does the answer address the question? (judge model)
- refusal accuracy: refuse what is not in the policy, answer what is.
"""

from dataclasses import dataclass
from enum import StrEnum

from pydantic import BaseModel

from app.rag.retriever import RetrievedChunk
from evals.golden import Category


class Relevancy(StrEnum):
    """How well an answer addresses its question, as the judge sees it."""

    FULLY = "fully"
    PARTLY = "partly"
    NO = "no"


RELEVANCY_SCORES = {Relevancy.FULLY: 1.0, Relevancy.PARTLY: 0.5, Relevancy.NO: 0.0}


class QuestionResult(BaseModel):
    """Everything measured for one golden question."""

    id: str
    category: Category
    question: str
    answer: str
    # None in a retrieval-only run, where no answer was written.
    refused: bool | None = None
    # None where the metric does not apply: refusals have no source page to find.
    retrieval_hit: bool | None = None
    retrieval_rank: int | None = None
    faithfulness: float | None = None
    relevancy: float | None = None
    # True when the bot did what the category asks: refused a refusal, answered the rest.
    behaved_correctly: bool | None = None
    error: str | None = None
    seconds: float = 0.0


@dataclass(frozen=True)
class RetrievalScore:
    """Whether and where search found the right page."""

    hit: bool
    # 1 is the best. None when no excerpt came from a source page.
    rank: int | None


def overlaps(chunk: RetrievedChunk, source_pages: list[int]) -> bool:
    """Say whether a chunk's page range touches any of the source pages."""
    return any(chunk.page_start <= page <= chunk.page_end for page in source_pages)


def retrieval_score(chunks: list[RetrievedChunk], source_pages: list[int]) -> RetrievalScore:
    """Find the first excerpt that comes from a source page."""
    for position, chunk in enumerate(chunks, start=1):
        if overlaps(chunk, source_pages):
            return RetrievalScore(hit=True, rank=position)
    return RetrievalScore(hit=False, rank=None)


def faithfulness_score(supported_flags: list[bool]) -> float | None:
    """Return the share of claims that are supported. None if the answer made no claims."""
    if not supported_flags:
        return None
    return sum(supported_flags) / len(supported_flags)


def behaved_correctly(category: Category, refused: bool) -> bool:
    """A refusal question must be refused. Any other question must be answered."""
    return refused if category is Category.SHOULD_REFUSE else not refused


def mean(values: list[float]) -> float | None:
    """Average, or None for no values. Never a misleading zero."""
    return round(sum(values) / len(values), 3) if values else None


def summarise(results: list[QuestionResult]) -> dict[str, float | int | None]:
    """Average the scores over a run. Metrics only count the questions they apply to."""
    scored = [result for result in results if result.error is None]
    answerable = [result for result in scored if result.category is not Category.SHOULD_REFUSE]
    refusals = [result for result in scored if result.category is Category.SHOULD_REFUSE]
    ranked = [result for result in answerable if result.retrieval_hit is not None]
    return {
        "questions": len(results),
        "errors": len(results) - len(scored),
        "retrieval_hit_rate": mean([float(result.retrieval_hit) for result in ranked]),
        # Mean of 1/rank; a miss counts as 0. Rewards putting the right page near the top.
        "retrieval_mrr": mean(
            [1 / result.retrieval_rank if result.retrieval_rank else 0.0 for result in ranked]
        ),
        "faithfulness": mean(
            [result.faithfulness for result in answerable if result.faithfulness is not None]
        ),
        "relevancy": mean(
            [result.relevancy for result in answerable if result.relevancy is not None]
        ),
        # Of the questions that must be refused, how many were.
        "refusal_accuracy": mean(
            [float(result.refused) for result in refusals if result.refused is not None]
        ),
        # Of the questions that have an answer, how many were wrongly refused.
        "false_refusal_rate": mean(
            [float(result.refused) for result in answerable if result.refused is not None]
        ),
    }
