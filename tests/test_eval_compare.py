"""Tests for the run comparison table."""

import json

from evals import compare


def write_report(directory, name: str, label: str | None, **summary: object) -> None:
    """Save a minimal report."""
    report = {
        "run": {"label": label, "chunk_tokens": 400, "top_k": 5, "rerank_enabled": True},
        "summary": summary,
    }
    (directory / name).write_text(json.dumps(report), encoding="utf-8")


def test_the_newest_run_with_a_label_wins_and_unlabelled_runs_are_skipped(tmp_path) -> None:
    write_report(tmp_path, "1.json", "baseline", retrieval_mrr=0.5)
    write_report(tmp_path, "2.json", "baseline", retrieval_mrr=0.9)
    write_report(tmp_path, "3.json", None, retrieval_mrr=0.1)

    runs = compare.load_runs(tmp_path)

    assert len(runs) == 1
    assert runs[0]["summary"]["retrieval_mrr"] == 0.9


def test_labels_choose_and_order_the_rows(tmp_path) -> None:
    write_report(tmp_path, "1.json", "a")
    write_report(tmp_path, "2.json", "b")

    runs = compare.load_runs(tmp_path, ["b", "a", "missing"])

    assert [run["run"]["label"] for run in runs] == ["b", "a"]


def test_the_table_shows_numbers_switches_and_dashes(tmp_path) -> None:
    write_report(
        tmp_path, "1.json", "baseline", questions=50, errors=0, retrieval_hit_rate=1.0,
        retrieval_mrr=0.9,
    )

    table = compare.markdown_table(compare.load_runs(tmp_path))

    lines = table.splitlines()
    assert lines[0].startswith("| Run | Questions | Errors | Chunk | Top-k | Rerank | Hit rate |")
    assert lines[2] == "| baseline | 50 | 0 | 400 | 5 | on | 1.00 | 0.90 | - | - | - | - |"
