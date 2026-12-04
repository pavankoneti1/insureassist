"""Print a table that compares saved runs, one row per run.

Usage:  python -m evals.compare [label ...]
With no labels, every run in evals/results that has a label is shown, newest last.
"""

import json
import sys
from pathlib import Path

RESULTS_DIRECTORY = Path(__file__).parent / "results"
COLUMNS = (
    ("label", "Run"),
    ("questions", "Questions"),
    ("errors", "Errors"),
    ("chunk_tokens", "Chunk"),
    ("top_k", "Top-k"),
    ("rerank_enabled", "Rerank"),
    ("retrieval_hit_rate", "Hit rate"),
    ("retrieval_mrr", "MRR"),
    ("faithfulness", "Faithful"),
    ("relevancy", "Relevancy"),
    ("refusal_accuracy", "Refusal acc."),
    ("false_refusal_rate", "False refusal"),
)


def load_runs(directory: Path = RESULTS_DIRECTORY, labels: list[str] | None = None) -> list[dict]:
    """Read saved reports. The newest run with each label wins. Unlabelled runs are skipped."""
    newest: dict[str, dict] = {}
    for path in sorted(directory.glob("*.json")):
        report = json.loads(path.read_text(encoding="utf-8"))
        label = report["run"].get("label")
        if label and (not labels or label in labels):
            newest[label] = report
    if labels:
        return [newest[label] for label in labels if label in newest]
    return list(newest.values())


def format_cell(key: str, report: dict) -> str:
    """Show one value: numbers to two places, missing values as a dash."""
    value = report["run"].get(key, report["summary"].get(key))
    if value is None:
        return "-"
    if isinstance(value, bool):
        return "on" if value else "off"
    return f"{value:.2f}" if isinstance(value, float) else str(value)


def markdown_table(reports: list[dict]) -> str:
    """Build a Markdown table of the given runs."""
    header = "| " + " | ".join(title for _, title in COLUMNS) + " |"
    divider = "|" + "|".join("---" for _ in COLUMNS) + "|"
    rows = [
        "| " + " | ".join(format_cell(key, report) for key, _ in COLUMNS) + " |"
        for report in reports
    ]
    return "\n".join([header, divider, *rows])


if __name__ == "__main__":
    print(markdown_table(load_runs(labels=sys.argv[1:] or None)))
