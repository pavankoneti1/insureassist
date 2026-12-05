"""Tests for the CI retrieval gate and its invented sample policy."""

import json

import fitz
import pytest

from evals import ci_fixture, ci_gate
from evals.golden import load_golden_set

BASELINE = {"retrieval_hit_rate": 1.0, "retrieval_mrr": 0.9, "tolerance": 0.05}


def test_fixture_pdf_has_one_pdf_page_per_text_page(tmp_path):
    """Each `=== PAGE ===` section must land on its own PDF page, or cited pages are wrong."""
    pdf_path = ci_fixture.build_pdf(tmp_path / ci_fixture.PDF_NAME)
    with fitz.open(pdf_path) as pdf:
        assert pdf.page_count == len(ci_fixture.read_pages())


def test_every_ci_question_evidence_is_on_its_cited_page(tmp_path):
    """The expected page of each question must really contain its evidence text."""
    pdf_path = ci_fixture.build_pdf(tmp_path / ci_fixture.PDF_NAME)
    questions = load_golden_set(ci_fixture.QUESTIONS)
    with fitz.open(pdf_path) as pdf:
        for question in questions:
            page_text = " ".join(pdf[question.source_pages[0] - 1].get_text().split())
            assert " ".join(question.evidence.split()) in page_text, question.id


def test_gate_passes_when_metrics_match_the_baseline():
    summary = {"retrieval_hit_rate": 1.0, "retrieval_mrr": 0.9}
    assert ci_gate.find_regressions(summary, BASELINE) == []


def test_gate_tolerates_a_small_drop():
    summary = {"retrieval_hit_rate": 0.95, "retrieval_mrr": 0.86}
    assert ci_gate.find_regressions(summary, BASELINE) == []


def test_gate_fails_on_a_big_drop_and_names_the_metric():
    summary = {"retrieval_hit_rate": 0.85, "retrieval_mrr": 0.9}
    problems = ci_gate.find_regressions(summary, BASELINE)
    assert len(problems) == 1
    assert "retrieval_hit_rate" in problems[0]


def test_gate_fails_when_a_metric_is_missing():
    assert ci_gate.find_regressions({"retrieval_mrr": 0.9}, BASELINE)


def test_markdown_report_shows_the_verdict():
    summary = {"retrieval_hit_rate": 0.5, "retrieval_mrr": 0.9}
    problems = ci_gate.find_regressions(summary, BASELINE)
    report = ci_gate.markdown_report(summary, BASELINE, problems)
    assert "FAILED" in report
    assert "| retrieval_mrr | 0.9 | 0.9 |" in report
    assert ci_gate.markdown_report(summary, BASELINE, []).endswith("Passed.")


def test_write_baseline_round_trips(tmp_path):
    path = tmp_path / "baseline.json"
    ci_gate.write_baseline(
        {"retrieval_hit_rate": 1.0, "retrieval_mrr": 0.8, "questions": 20}, path
    )
    assert json.loads(path.read_text()) == {
        "retrieval_hit_rate": 1.0,
        "retrieval_mrr": 0.8,
        "tolerance": ci_gate.DEFAULT_TOLERANCE,
        "questions": 20,
    }
    assert ci_gate.load_baseline(path)["retrieval_mrr"] == pytest.approx(0.8)


def test_committed_baseline_has_the_gated_metrics():
    baseline = ci_gate.load_baseline()
    assert all(metric in baseline for metric in ci_gate.GATED_METRICS)
