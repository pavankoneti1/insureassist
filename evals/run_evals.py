"""Run the golden set through the real answer pipeline and save the scores.

Usage (from the project root, with the stack running):
    python -m evals.run_evals [--limit 5] [--category factual] [--top-k 5] [--no-rerank]

It calls the real language models, so it uses quota. Each run is saved to
evals/results/<time>-<git sha>.json so runs can be compared later.
"""

import argparse
import asyncio
import json
import logging
import os
import subprocess
import time
import uuid
from datetime import UTC, datetime
from pathlib import Path

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import Settings, get_settings
from app.db import session
from app.db.models import Document, DocumentStatus
from app.llm import gateway
from app.observability import tracing
from app.rag import pipeline, prompts, retriever
from evals import judge
from evals.golden import Category, GoldenQuestion, load_golden_set
from evals.metrics import (
    QuestionResult,
    behaved_correctly,
    retrieval_score,
    summarise,
)

RESULTS_DIRECTORY = Path(__file__).parent / "results"

logger = logging.getLogger(__name__)


def git_state() -> tuple[str, bool]:
    """Return the short commit hash and whether there are uncommitted changes.

    Inside Docker there is no git, so the caller passes the hash in EVAL_GIT_SHA (and
    EVAL_GIT_DIRTY=1 if the tree had changes).
    """
    if sha_from_environment := os.environ.get("EVAL_GIT_SHA"):
        return sha_from_environment, os.environ.get("EVAL_GIT_DIRTY") == "1"
    sha = subprocess.run(  # noqa: S603 - fixed command, no user input
        ["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=True
    ).stdout.strip()
    changes = subprocess.run(  # noqa: S603
        ["git", "status", "--porcelain"], capture_output=True, text=True, check=True
    ).stdout.strip()
    return sha, bool(changes)


def select_questions(
    questions: list[GoldenQuestion], category: Category | None, limit: int | None
) -> list[GoldenQuestion]:
    """Keep one category if asked, then the first `limit` questions."""
    chosen = [question for question in questions if category in (None, question.category)]
    return chosen[:limit] if limit else chosen


async def find_documents(database: AsyncSession, filenames: set[str]) -> dict[str, uuid.UUID]:
    """Map each wanted filename to its ready document. Raises if one is missing."""
    rows = await database.execute(
        select(Document.filename, Document.id).where(
            Document.filename.in_(filenames), Document.status == DocumentStatus.READY
        )
    )
    found = {filename: document_id for filename, document_id in rows}
    missing = filenames - found.keys()
    if missing:
        raise SystemExit(f"These documents are not uploaded and ready: {sorted(missing)}")
    return found


async def evaluate_question(
    database: AsyncSession,
    document_id: uuid.UUID,
    question: GoldenQuestion,
    settings: Settings,
    top_k: int,
    use_judge: bool,
) -> QuestionResult:
    """Answer one golden question and score the answer."""
    started_at = time.perf_counter()
    # One trace per question, tagged so a run's traces can be filtered in Langfuse.
    trace = tracing.start_trace(
        "eval_question",
        question.question,
        metadata={"id": question.id, "expected_answer": question.expected_answer},
        tags=["eval", question.category.value, git_state()[0]],
    )
    answered = await pipeline.answer_with_context(
        database, document_id, question.question, settings, top_k
    )
    refused = answered.check.not_found
    result = QuestionResult(
        id=question.id,
        category=question.category,
        question=question.question,
        answer=answered.answer,
        refused=refused,
        behaved_correctly=behaved_correctly(question.category, refused),
    )
    if question.category is not Category.SHOULD_REFUSE:
        score = retrieval_score(answered.chunks, question.source_pages)
        result.retrieval_hit, result.retrieval_rank = score.hit, score.rank
        # A refusal has no claims to check and nothing to judge for relevancy.
        if use_judge and not refused:
            result.faithfulness = await judge.judge_faithfulness(
                question.question, answered.answer, answered.chunks, settings
            )
            result.relevancy = await judge.judge_relevancy(
                question.question, answered.answer, settings
            )
    result.seconds = round(time.perf_counter() - started_at, 2)
    trace.finish(answered.answer, {"refused": refused})
    attach_scores(trace, result)
    return result


def attach_scores(trace: tracing.Trace, result: QuestionResult) -> None:
    """Put the scores on the trace, so a low score links straight to what went wrong."""
    scores = {
        "behaved_correctly": float(result.behaved_correctly),
        "retrieval_hit": None if result.retrieval_hit is None else float(result.retrieval_hit),
        "faithfulness": result.faithfulness,
        "relevancy": result.relevancy,
    }
    for name, value in scores.items():
        if value is not None:
            trace.score(name, value)


def build_report(
    results: list[QuestionResult], settings: Settings, top_k: int, use_judge: bool, stopped: bool
) -> dict:
    """Combine the scores with everything needed to reproduce the run."""
    sha, dirty = git_state()
    return {
        "run": {
            "started_at": datetime.now(UTC).isoformat(timespec="seconds"),
            "git_sha": sha,
            "uncommitted_changes": dirty,
            "answer_prompt_version": prompts.PROMPT_VERSION,
            "judge_prompt_version": judge.JUDGE_PROMPT_VERSION if use_judge else None,
            "models": [model.name for model in gateway.available_models(settings)],
            "top_k": top_k,
            "rerank_enabled": settings.rerank_enabled,
            # True if the models' daily limit ended the run early.
            "stopped_early": stopped,
        },
        "summary": summarise(results),
        "results": [result.model_dump(mode="json") for result in results],
    }


def save_report(report: dict, directory: Path = RESULTS_DIRECTORY) -> Path:
    """Write the report as JSON, named by time and commit, and return its path."""
    directory.mkdir(parents=True, exist_ok=True)
    stamp = report["run"]["started_at"].replace(":", "").replace("-", "")[:15]
    path = directory / f"{stamp}-{report['run']['git_sha']}.json"
    path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return path


def parse_arguments(argv: list[str] | None = None) -> argparse.Namespace:
    """Read the command line."""
    parser = argparse.ArgumentParser(description="Score the chatbot on the golden set.")
    parser.add_argument("--limit", type=int, help="Only the first N questions.")
    parser.add_argument("--category", type=Category, help="Only factual, tricky or should_refuse.")
    parser.add_argument("--top-k", type=int, default=retriever.DEFAULT_TOP_K)
    parser.add_argument("--no-rerank", action="store_true", help="Skip the reranker.")
    parser.add_argument("--no-judge", action="store_true", help="Skip faithfulness and relevancy.")
    return parser.parse_args(argv)


async def run(arguments: argparse.Namespace) -> Path:
    """Evaluate the chosen questions one by one and save the report."""
    settings = get_settings().model_copy(update={"rerank_enabled": not arguments.no_rerank})
    questions = select_questions(load_golden_set(), arguments.category, arguments.limit)
    results: list[QuestionResult] = []
    stopped = False
    async with AsyncSession(session.get_engine()) as database:
        documents = await find_documents(database, {question.document for question in questions})
        for question in questions:
            try:
                result = await evaluate_question(
                    database,
                    documents[question.document],
                    question,
                    settings,
                    arguments.top_k,
                    not arguments.no_judge,
                )
            except gateway.LLMQuotaExhaustedError:
                # Every later question would fail too, and each try uses up quota.
                stopped = True
                print(f"Daily limit reached at {question.id}; saving what was scored.")
                break
            except Exception as error:  # noqa: BLE001 - one bad question must not end the run
                await database.rollback()
                result = QuestionResult(
                    id=question.id,
                    category=question.category,
                    question=question.question,
                    answer="",
                    refused=False,
                    behaved_correctly=False,
                    error=type(error).__name__,
                )
            results.append(result)
            print(f"{question.id} {question.category.value:13} "
                  f"hit={result.retrieval_hit} refused={result.refused} "
                  f"faith={result.faithfulness} rel={result.relevancy} err={result.error}")
    await session.close_engine()
    # Traces are sent in the background; wait so none are lost when the script ends.
    tracing.flush()
    report = build_report(results, settings, arguments.top_k, not arguments.no_judge, stopped)
    path = save_report(report)
    print(json.dumps(report["summary"], indent=2))
    print(f"Saved {path}")
    return path


if __name__ == "__main__":
    asyncio.run(run(parse_arguments()))
