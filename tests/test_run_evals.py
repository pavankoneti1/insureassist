"""Tests for the evaluation runner. The pipeline and the judge are replaced."""

import asyncio
import json
import uuid
from unittest.mock import AsyncMock

import pytest

from app.core.config import Settings
from app.rag import pipeline, prompts
from app.rag.retriever import RetrievedChunk
from evals import judge, run_evals
from evals.golden import Category, GoldenQuestion
from evals.metrics import QuestionResult

DOCUMENT_ID = uuid.uuid4()
SETTINGS = Settings(_env_file=None)


def question(category: Category = Category.FACTUAL, **changes: object) -> GoldenQuestion:
    """A golden question."""
    values: dict = {
        "id": "q01",
        "category": category,
        "document": "p.pdf",
        "question": "Waiting period?",
        "expected_answer": "24 months",
    }
    if category is not Category.SHOULD_REFUSE:
        values |= {"source_pages": [7], "evidence": "24 months"}
    return GoldenQuestion(**(values | changes))


def answered(text: str, page: int = 7) -> pipeline.AnsweredQuestion:
    """What the pipeline returns for an answer built from one chunk."""
    chunks = [RetrievedChunk(DOCUMENT_ID, "p.pdf", 0, page, page, None, "24 months", 1.0)]
    return pipeline.AnsweredQuestion(text, chunks, pipeline.check_answer(text, chunks))


def fake_pipeline(monkeypatch: pytest.MonkeyPatch, reply: pipeline.AnsweredQuestion) -> None:
    """Replace the pipeline and both judge calls."""
    monkeypatch.setattr(pipeline, "answer_with_context", AsyncMock(return_value=reply))
    monkeypatch.setattr(judge, "judge_faithfulness", AsyncMock(return_value=1.0))
    monkeypatch.setattr(judge, "judge_relevancy", AsyncMock(return_value=0.5))


def evaluate(item: GoldenQuestion, use_judge: bool = True) -> QuestionResult:
    return asyncio.run(
        run_evals.evaluate_question(AsyncMock(), DOCUMENT_ID, item, SETTINGS, 5, use_judge)
    )


def test_an_answered_question_is_scored_on_retrieval_and_the_judge(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_pipeline(monkeypatch, answered("It is 24 months [1]."))

    result = evaluate(question())

    assert (result.retrieval_hit, result.retrieval_rank) == (True, 1)
    assert (result.faithfulness, result.relevancy) == (1.0, 0.5)
    assert not result.refused
    assert result.behaved_correctly


def test_retrieval_misses_when_the_source_page_is_not_retrieved(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_pipeline(monkeypatch, answered("It is 24 months [1].", page=3))

    assert evaluate(question()).retrieval_hit is False


def test_a_refusal_question_that_is_refused_behaves_correctly_and_is_not_judged(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_pipeline(monkeypatch, answered(prompts.NOT_FOUND_REPLY))

    result = evaluate(question(Category.SHOULD_REFUSE))

    assert result.refused
    assert result.behaved_correctly
    assert result.retrieval_hit is None
    judge.judge_faithfulness.assert_not_called()


def test_a_wrongly_refused_answerable_question_is_not_judged(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_pipeline(monkeypatch, answered(prompts.NOT_FOUND_REPLY))

    result = evaluate(question())

    assert result.refused
    assert not result.behaved_correctly
    assert result.faithfulness is None
    judge.judge_relevancy.assert_not_called()


def test_no_judge_skips_the_judge_calls(monkeypatch: pytest.MonkeyPatch) -> None:
    fake_pipeline(monkeypatch, answered("It is 24 months [1]."))

    result = evaluate(question(), use_judge=False)

    assert result.faithfulness is None
    judge.judge_faithfulness.assert_not_called()


def test_select_questions_filters_by_category_then_limits() -> None:
    items = [
        question(id="a"),
        question(Category.SHOULD_REFUSE, id="b"),
        question(id="c"),
        question(id="d"),
    ]

    chosen = run_evals.select_questions(items, Category.FACTUAL, 2)

    assert [item.id for item in chosen] == ["a", "c"]
    assert len(run_evals.select_questions(items, None, None)) == 4


def test_report_is_saved_under_the_time_and_commit(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    monkeypatch.setattr(run_evals, "git_state", lambda: ("abc1234", True))
    result = QuestionResult(
        id="q01", category=Category.FACTUAL, question="Q?", answer="A", refused=False,
        behaved_correctly=True,
    )

    arguments = run_evals.parse_arguments(["--label", "no-rerank", "--top-k", "3"])

    report = run_evals.build_report([result], SETTINGS, arguments, stopped=False)
    path = run_evals.save_report(report, tmp_path)

    assert path.name.endswith("-abc1234-no-rerank.json")
    assert report["run"]["top_k"] == 3
    assert report["run"]["label"] == "no-rerank"
    assert report["run"]["database"] == "main"
    saved = json.loads(path.read_text(encoding="utf-8"))
    assert saved["run"]["git_sha"] == "abc1234"
    assert saved["run"]["uncommitted_changes"] is True
    assert saved["summary"]["questions"] == 1
    assert saved["results"][0]["id"] == "q01"


def test_git_state_can_be_passed_in_where_there_is_no_git(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("EVAL_GIT_SHA", "deadbee")
    monkeypatch.setenv("EVAL_GIT_DIRTY", "1")

    assert run_evals.git_state() == ("deadbee", True)


def test_scores_are_attached_to_the_trace_where_they_apply(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Metrics that do not apply (None) are not sent as zeros."""
    from types import SimpleNamespace

    from app.observability import tracing

    events: list[tuple[str, dict]] = []
    collector = SimpleNamespace(add=lambda kind, body: events.append((kind, body)))
    tracing.set_sender_for_tests(collector)
    monkeypatch.setattr(run_evals, "git_state", lambda: ("abc1234", False))
    fake_pipeline(monkeypatch, answered("It is 24 months [1]."))
    try:
        evaluate(question())
    finally:
        tracing.set_sender_for_tests(None)
        tracing._current.set(None)

    scores = {body["name"]: body["value"] for kind, body in events if kind == "score-create"}
    assert scores == {
        "behaved_correctly": 1.0,
        "retrieval_hit": 1.0,
        "faithfulness": 1.0,
        "relevancy": 0.5,
    }
    trace = next(body for kind, body in events if kind == "trace-create")
    assert trace["tags"] == ["eval", "factual", "abc1234"]


def test_retrieval_only_scores_the_search_without_writing_an_answer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """No model is called, so the run costs no quota; refusal fields stay empty."""
    chunks = answered("x").chunks
    monkeypatch.setattr(pipeline, "retrieve_context", AsyncMock(return_value=("q", chunks)))
    generate = AsyncMock()
    monkeypatch.setattr(pipeline, "answer_with_context", generate)

    result = asyncio.run(
        run_evals.evaluate_question(
            AsyncMock(), DOCUMENT_ID, question(), SETTINGS, 5, True, retrieval_only=True
        )
    )

    assert (result.retrieval_hit, result.retrieval_rank) == (True, 1)
    assert result.refused is None
    assert result.behaved_correctly is None
    generate.assert_not_called()


def test_top_k_and_eval_database_are_recorded_in_the_report(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(run_evals, "git_state", lambda: ("abc1234", False))
    arguments = run_evals.parse_arguments(
        ["--eval-db", "--chunk-tokens", "800", "--retrieval-only"]
    )

    report = run_evals.build_report([], SETTINGS, arguments, stopped=False)

    assert report["run"]["database"] == "experiment"
    assert report["run"]["chunk_tokens"] == 800
    assert report["run"]["retrieval_only"] is True
    assert report["run"]["judge_prompt_version"] is None
