"""Tests for the evaluation scores: plain arithmetic, checked by hand."""

import uuid

import pytest

from app.rag.retriever import RetrievedChunk
from evals import metrics
from evals.golden import Category
from evals.metrics import QuestionResult


def chunk(start: int, end: int | None = None) -> RetrievedChunk:
    """A search result covering pages start..end."""
    return RetrievedChunk(uuid.uuid4(), "p.pdf", 0, start, end or start, None, "text", 1.0)


def result(category: Category = Category.FACTUAL, **changes: object) -> QuestionResult:
    """A scored question with sensible defaults."""
    values = {
        "id": "q01",
        "category": category,
        "question": "Q?",
        "answer": "A",
        "refused": False,
        "behaved_correctly": True,
    }
    return QuestionResult(**(values | changes))


def test_retrieval_hit_finds_the_first_chunk_on_a_source_page() -> None:
    score = metrics.retrieval_score([chunk(2), chunk(4, 5), chunk(7)], [5, 9])

    assert score == metrics.RetrievalScore(hit=True, rank=2)


def test_retrieval_miss_has_no_rank() -> None:
    assert metrics.retrieval_score([chunk(2), chunk(3)], [9]) == metrics.RetrievalScore(False, None)


def test_a_chunk_spanning_pages_counts_for_each_of_them() -> None:
    assert metrics.overlaps(chunk(7, 8), [8])
    assert not metrics.overlaps(chunk(7, 8), [9])


@pytest.mark.parametrize(
    ("flags", "expected"), [([True, True, False, True], 0.75), ([False], 0.0), ([], None)]
)
def test_faithfulness_is_the_share_of_supported_claims(
    flags: list[bool], expected: float | None
) -> None:
    assert metrics.faithfulness_score(flags) == expected


def test_a_refusal_question_must_be_refused_and_others_answered() -> None:
    assert metrics.behaved_correctly(Category.SHOULD_REFUSE, refused=True)
    assert not metrics.behaved_correctly(Category.SHOULD_REFUSE, refused=False)
    assert metrics.behaved_correctly(Category.TRICKY, refused=False)
    assert not metrics.behaved_correctly(Category.FACTUAL, refused=True)


def test_mean_of_nothing_is_none_not_zero() -> None:
    assert metrics.mean([]) is None
    assert metrics.mean([1.0, 0.0, 0.5]) == 0.5


def test_summary_counts_each_metric_only_where_it_applies() -> None:
    results = [
        result(retrieval_hit=True, retrieval_rank=1, faithfulness=1.0, relevancy=1.0),
        result(retrieval_hit=False, faithfulness=0.5, relevancy=0.5),
        result(retrieval_hit=True, retrieval_rank=2, refused=True, behaved_correctly=False),
        result(Category.SHOULD_REFUSE, refused=True),
        result(Category.SHOULD_REFUSE, refused=False, behaved_correctly=False),
        result(error="ValueError", behaved_correctly=False),
    ]

    summary = metrics.summarise(results)

    assert summary["questions"] == 6
    assert summary["errors"] == 1
    assert summary["retrieval_hit_rate"] == round(2 / 3, 3)
    assert summary["retrieval_mrr"] == round((1 + 0 + 0.5) / 3, 3)
    assert summary["faithfulness"] == 0.75
    assert summary["relevancy"] == 0.75
    assert summary["refusal_accuracy"] == 0.5
    assert summary["false_refusal_rate"] == round(1 / 3, 3)


def test_summary_of_an_empty_run_has_no_averages() -> None:
    summary = metrics.summarise([])

    assert summary["questions"] == 0
    assert summary["faithfulness"] is None


def test_a_retrieval_only_run_has_no_refusal_numbers() -> None:
    """Without answers there is nothing to count as refused: None, never a misleading 0."""
    results = [
        result(refused=None, behaved_correctly=None, retrieval_hit=True, retrieval_rank=1),
    ]

    summary = metrics.summarise(results)

    assert summary["retrieval_hit_rate"] == 1.0
    assert summary["false_refusal_rate"] is None
    assert summary["refusal_accuracy"] is None
