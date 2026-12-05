"""Checks on the golden set itself: wrong expected pages would make every score meaningless."""

import re
from collections import Counter
from functools import cache

import pymupdf
import pytest
from pydantic import ValidationError

from evals.golden import POLICY_DIRECTORY, Category, GoldenQuestion, load_golden_set

QUESTIONS = load_golden_set()
# The insurer PDFs are copyrighted, so they are not in the repository (or in CI).
PDFS_PRESENT = all((POLICY_DIRECTORY / question.document).is_file() for question in QUESTIONS)
needs_pdfs = pytest.mark.skipif(not PDFS_PRESENT, reason="the sample policy PDFs are not present")
ANSWERABLE = [question for question in QUESTIONS if question.category is not Category.SHOULD_REFUSE]


def normalise(text: str) -> str:
    """Lowercase and collapse whitespace and curly quotes, so PDF line breaks do not matter."""
    text = text.replace("\u2019", "'").replace("\u2018", "'")
    return re.sub(r"\s+", " ", text).strip().lower()


@cache
def page_texts(filename: str) -> list[str]:
    """Return the normalised text of each page of a sample policy."""
    with pymupdf.open(POLICY_DIRECTORY / filename) as document:
        return [normalise(page.get_text()) for page in document]


def test_the_set_has_fifty_questions_in_the_planned_mix() -> None:
    counts = Counter(question.category for question in QUESTIONS)

    assert len(QUESTIONS) == 50
    assert counts == {Category.FACTUAL: 30, Category.TRICKY: 10, Category.SHOULD_REFUSE: 10}


def test_ids_and_questions_are_unique() -> None:
    assert len({question.id for question in QUESTIONS}) == len(QUESTIONS)
    assert len({question.question for question in QUESTIONS}) == len(QUESTIONS)


@needs_pdfs
def test_every_document_exists() -> None:
    for question in QUESTIONS:
        assert (POLICY_DIRECTORY / question.document).is_file(), question.id


@needs_pdfs
@pytest.mark.parametrize("question", ANSWERABLE, ids=lambda question: question.id)
def test_evidence_is_on_a_cited_page(question: GoldenQuestion) -> None:
    """The quote must really appear on one of the pages the answer is said to be on."""
    pages = page_texts(question.document)
    assert all(1 <= number <= len(pages) for number in question.source_pages)

    cited_text = " ".join(pages[number - 1] for number in question.source_pages)

    assert normalise(question.evidence) in cited_text


def test_an_answerable_question_without_a_source_is_rejected() -> None:
    with pytest.raises(ValidationError):
        GoldenQuestion(
            id="x", category=Category.FACTUAL, document="a.pdf", question="Q?", expected_answer="A"
        )


def test_a_refusal_with_a_source_is_rejected() -> None:
    with pytest.raises(ValidationError):
        GoldenQuestion(
            id="x",
            category=Category.SHOULD_REFUSE,
            document="a.pdf",
            question="Q?",
            expected_answer="A",
            source_pages=[1],
            evidence="quote",
        )
