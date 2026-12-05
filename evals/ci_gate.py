"""The CI gate: fail if search quality drops.

It builds the invented sample policy, stores and chunks it in the current database, runs the
CI questions through search only (no language model, no keys, no quota) and compares hit rate
and MRR with the stored baseline.

Usage:  python -m evals.ci_gate [--update-baseline] [--eval-db]
Exit code 0 = passed, 1 = search got worse.
"""

import argparse
import asyncio
import json
import os
import sys
import tempfile
from pathlib import Path

from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import get_settings
from app.db import session
from app.ingestion import chunker, storage
from app.rag import retriever
from evals import ci_fixture, eval_database
from evals.golden import load_golden_set
from evals.metrics import QuestionResult, summarise
from evals.run_evals import evaluate_question, find_documents

# A drop bigger than this fails the gate. One question of twenty moves a rate by 0.05, so a
# single unlucky question is not enough to fail, but two are.
DEFAULT_TOLERANCE = 0.05
GATED_METRICS = ("retrieval_hit_rate", "retrieval_mrr")
MAX_FIXTURE_BYTES = 1024 * 1024


def load_baseline(path: Path = ci_fixture.BASELINE) -> dict:
    """Read the stored baseline numbers."""
    return json.loads(path.read_text(encoding="utf-8"))


def find_regressions(summary: dict, baseline: dict) -> list[str]:
    """Return a message for each gated metric that fell below the baseline by too much."""
    tolerance = baseline.get("tolerance", DEFAULT_TOLERANCE)
    problems = []
    for metric in GATED_METRICS:
        measured = summary.get(metric)
        if measured is None or measured < baseline[metric] - tolerance:
            problems.append(
                f"{metric}: {measured} is more than {tolerance} below the baseline "
                f"{baseline[metric]}"
            )
    return problems


def markdown_report(summary: dict, baseline: dict, problems: list[str]) -> str:
    """Write the gate's result as a small Markdown table for the CI summary page."""
    rows = [
        f"| {metric} | {baseline[metric]} | {summary.get(metric)} |" for metric in GATED_METRICS
    ]
    verdict = "FAILED: " + "; ".join(problems) if problems else "Passed."
    return "\n".join(
        [
            "### Retrieval gate",
            "",
            "| Metric | Baseline | This run |",
            "|---|---|---|",
            *rows,
            "",
            verdict,
        ]
    )


def write_baseline(summary: dict, path: Path = ci_fixture.BASELINE) -> None:
    """Store this run's numbers as the new baseline."""
    baseline = {metric: summary[metric] for metric in GATED_METRICS}
    baseline |= {"tolerance": DEFAULT_TOLERANCE, "questions": summary["questions"]}
    path.write_text(json.dumps(baseline, indent=2) + "\n", encoding="utf-8")


def store_fixture(workspace: Path) -> str:
    """Build the sample PDF, keep it under its hash in the upload folder, return the hash."""
    pdf_path = ci_fixture.build_pdf(workspace / "source" / ci_fixture.PDF_NAME)
    with pdf_path.open("rb") as handle:
        return storage.save_pdf(handle, workspace / "uploads", MAX_FIXTURE_BYTES).file_hash


async def measure(file_hash: str) -> dict:
    """Chunk the sample policy into the database and score search on the CI questions."""
    await eval_database.ingest_copies([(ci_fixture.PDF_NAME, file_hash)], chunker.MAX_TOKENS)
    questions = load_golden_set(ci_fixture.QUESTIONS)
    settings = get_settings()
    results: list[QuestionResult] = []
    try:
        async with AsyncSession(session.get_engine()) as database:
            documents = await find_documents(database, {q.document for q in questions})
            for question in questions:
                results.append(
                    await evaluate_question(
                        database,
                        documents[question.document],
                        question,
                        settings,
                        retriever.DEFAULT_TOP_K,
                        use_judge=False,
                        retrieval_only=True,
                    )
                )
    finally:
        await session.close_engine()
    return summarise(results)


def main(argv: list[str] | None = None) -> int:
    """Run the gate and return the process exit code."""
    parser = argparse.ArgumentParser(description="Fail if search quality drops.")
    parser.add_argument("--update-baseline", action="store_true")
    parser.add_argument("--eval-db", action="store_true", help="Use the experiment database.")
    arguments = parser.parse_args(argv)

    with tempfile.TemporaryDirectory() as workspace:
        # Uploads go to a throwaway folder, never into the real upload folder.
        os.environ["UPLOAD_DIR"] = str(Path(workspace) / "uploads")
        get_settings.cache_clear()
        if arguments.eval_db:
            eval_database.use_eval_database()
        file_hash = store_fixture(Path(workspace))
        summary = asyncio.run(measure(file_hash))

    if arguments.update_baseline:
        write_baseline(summary)
        print(f"Baseline updated: {({m: summary[m] for m in GATED_METRICS})}")
        return 0
    baseline = load_baseline()
    problems = find_regressions(summary, baseline)
    report = markdown_report(summary, baseline, problems)
    print(report)
    if summary_file := os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(summary_file, "a", encoding="utf-8") as handle:
            handle.write(report + "\n")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
