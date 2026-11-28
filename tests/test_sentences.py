"""Tests for rebuilding sentences from PDF lines. One word counts as one token."""
import pytest

from app.ingestion.sentences import Line, ends_sentence, join_into_sentences, split_sentences


def count_words(text: str) -> int:
    """One word is one token in these tests."""
    return len(text.split())


def sentences(texts: list[str], limit: int = 50) -> list[str]:
    """Join lines from page 1 and return only the text."""
    lines = [Line(text, 1) for text in texts]
    return [line.text for line in join_into_sentences(lines, limit, count_words)]


@pytest.mark.parametrize(
    ("text", "complete"),
    [
        ("Cover ends here.", True),
        ("Exclusions:", True),
        ("loss of one eye;", True),
        ('as defined (see "Hospital.")', True),
        ("The limit is Rs.", False),
        ("expenses, e.g.", False),
        ("v.", False),
        ("12.", False),
        ("must be sent within", False),
        ("", False),
    ],
)
def test_sentence_endings(text: str, complete: bool) -> None:
    """Abbreviations and list markers do not end a sentence."""
    assert ends_sentence(text) is complete


@pytest.mark.parametrize(
    ("text", "pieces"),
    [
        ("payment for it. In the event", ["payment for it.", "In the event"]),
        ("up to Rs. Five lakhs", ["up to Rs. Five lakhs"]),
        ("vi. In the event of death", ["vi. In the event of death"]),
        ("under clause 4.2 of the policy", ["under clause 4.2 of the policy"]),
        ("Is it covered? Yes it is", ["Is it covered?", "Yes it is"]),
    ],
)
def test_lines_are_split_only_between_sentences(text: str, pieces: list[str]) -> None:
    """Numbers, markers and abbreviations stay with their sentence."""
    assert split_sentences(text) == pieces


def test_wrapped_lines_become_one_sentence() -> None:
    """A sentence broken over lines is joined, and the next one starts separately."""
    result = sentences(["You must give Us the", "documents. We then", "review them."])

    assert result == ["You must give Us the documents.", "We then review them."]


def test_a_list_item_starts_a_new_sentence() -> None:
    """Items without a full stop are still separated."""
    assert sentences(["a. first item", "b. second item"]) == ["a. first item", "b. second item"]


def test_section_heading_stands_alone() -> None:
    """A section title is not joined to the text below it."""
    result = sentences(["SECTION D: EXCLUSIONS", "We shall not pay."])

    assert result == ["SECTION D: EXCLUSIONS", "We shall not pay."]


def test_sentence_across_pages_keeps_both_page_numbers() -> None:
    """The joined sentence records its first and last page, and its size."""
    (joined,) = join_into_sentences(
        [Line("cover starts", 4), Line("after two years.", 5)], 50, count_words
    )

    assert (joined.page, joined.last_page, joined.tokens) == (4, 5, 5)


def test_oversized_sentence_falls_back_to_its_lines() -> None:
    """Tables and very long clauses are cut at line ends, then between words."""
    result = sentences(["one two three", "four five six seven eight nine ten"], limit=4)

    assert result == ["one two three", "four five six seven", "eight nine ten"]
