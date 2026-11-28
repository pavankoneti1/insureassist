"""Tests for chunking. Tokens are counted as words, so sizes are easy to reason about."""
import pytest

from app.ingestion import chunker
from app.ingestion.parser import Page


def count_words(text: str) -> int:
    """One word is one token in these tests."""
    return len(text.split())


def chunk(pages: list[Page], max_tokens: int = 20, overlap_tokens: int = 5) -> list[chunker.Chunk]:
    """Chunk and return only the chunks."""
    return chunker.chunk_pages(pages, count_words, max_tokens, overlap_tokens)[0]


def body_line(number: int) -> str:
    """A distinct five-word line."""
    return f"line {number} of the body"


def test_repeated_headers_are_removed_from_page_edges() -> None:
    """Lines on most pages near the edge are dropped and reported."""
    pages = [Page(n, f"Acme Insurance Limited\nunique text {n}") for n in range(1, 5)]

    chunks, removed = chunker.chunk_pages(pages, count_words)

    assert removed == {"Acme Insurance Limited"}
    assert "Acme" not in "".join(c.content for c in chunks)
    assert "unique text 3" in "".join(c.content for c in chunks)


def test_repeated_text_in_the_middle_of_a_page_is_kept() -> None:
    """Only the top and bottom of a page can hold headers."""
    def page(number: int) -> Page:
        """A long page with the same sentence in its middle."""
        before = [f"page {number} before {i}" for i in range(chunker.EDGE_LINES)]
        after = [f"page {number} after {i}" for i in range(chunker.EDGE_LINES)]
        return Page(number, "\n".join([*before, "Exclusions apply here", *after]))

    cleaned, removed = chunker.clean_pages([page(n) for n in range(1, 5)])

    assert removed == set()
    assert sum(line.text == "Exclusions apply here" for line in cleaned) == 4


def test_short_documents_keep_every_line() -> None:
    """Two pages are too few to tell a header from content."""
    pages = [Page(1, "Same title\none"), Page(2, "Same title\ntwo")]

    assert chunker.clean_pages(pages)[1] == set()


def test_identical_pages_are_not_emptied() -> None:
    """If removal would leave nothing, the text is real content."""
    pages = [Page(n, "Only this sentence") for n in range(1, 5)]

    cleaned, removed = chunker.clean_pages(pages)

    assert (len(cleaned), removed) == (4, set())


@pytest.mark.parametrize(
    ("lines", "expected"),
    [
        (["a.", "Such expenses"], ["a. Such expenses"]),
        (["iv)", "Cover ends"], ["iv) Cover ends"]),
        (["1.", "a)", "Nested item"], ["1. a) Nested item"]),
        (["Ends with marker", "b."], ["Ends with marker", "b."]),
        (["A normal sentence."], ["A normal sentence."]),
    ],
)
def test_lone_list_markers_are_rejoined(lines: list[str], expected: list[str]) -> None:
    """Markers move back in front of their text."""
    assert chunker.join_list_markers(lines) == expected


def test_each_clause_heading_is_recorded() -> None:
    """Large clauses become separate chunks labelled with section and clause."""
    text = "\n".join(
        [
            "SECTION B: DEFINITIONS",
            "1. Accident means",
            "a sudden unforeseen and involuntary event caused by external visible means here",
            "2. Hospital means",
            "any institution established for in patient care and day care treatment of illness",
        ]
    )

    chunks = chunk([Page(1, text)], max_tokens=18, overlap_tokens=4)

    headings = [c.section_heading for c in chunks]
    assert "SECTION B: DEFINITIONS > 1. Accident means" in headings
    assert "SECTION B: DEFINITIONS > 2. Hospital means" in headings
    accident = next(c for c in chunks if "Accident" in c.content)
    assert "Hospital" not in accident.content


def test_small_clauses_in_one_section_share_a_chunk() -> None:
    """Tiny neighbours are joined."""
    text = "SECTION A: TERMS\n1. Alpha\nshort\n2. Beta\nshort"

    chunks = chunk([Page(1, text)])

    assert len(chunks) == 1
    assert chunks[0].section_heading == "SECTION A: TERMS > 1. Alpha"


def test_a_later_clause_does_not_name_the_text_before_it() -> None:
    """When the chunk starts with unlabelled text, only the section is cited."""
    text = "SECTION A: TERMS\nintroduction without a clause heading\n3. Gamma\nshort"

    (only,) = chunk([Page(1, text)])

    assert only.section_heading == "SECTION A: TERMS"


def test_sections_are_never_merged() -> None:
    """A chunk cannot cross a section boundary."""
    text = "SECTION A: ONE\nfirst\nSECTION B: TWO\nsecond"

    assert [c.section_heading for c in chunk([Page(1, text)])] == [
        "SECTION A: ONE",
        "SECTION B: TWO",
    ]


def test_long_clause_is_split_with_overlap_and_within_the_limit() -> None:
    """Neighbouring pieces repeat the last line, and none exceeds the limit."""
    text = "\n".join(body_line(n) for n in range(10))

    chunks = chunk([Page(1, text)], max_tokens=20, overlap_tokens=5)

    assert all(count_words(c.content) <= 20 for c in chunks)
    for previous, following in zip(chunks, chunks[1:], strict=False):
        assert previous.content.splitlines()[-1] == following.content.splitlines()[0]
    assert all(body_line(n) in "\n".join(c.content for c in chunks) for n in range(10))


def test_a_very_long_line_is_split_between_words() -> None:
    """One huge line still fits the limit and loses no words."""
    words = [f"w{n}" for n in range(100)]

    chunks = chunk([Page(1, " ".join(words))], max_tokens=20, overlap_tokens=5)

    assert all(count_words(c.content) <= 20 for c in chunks)
    assert set(words) == {word for c in chunks for word in c.content.split()}


def test_clause_crossing_pages_cites_both() -> None:
    """The page range covers the whole chunk."""
    pages = [Page(4, "1. Waiting period\ncover starts"), Page(5, "after 24 months")]

    (only,) = chunk(pages)

    assert (only.page_start, only.page_end) == (4, 5)


def test_offsets_point_at_the_content() -> None:
    """char_start and char_end locate each chunk in the cleaned text, even with equal lines."""
    pages = [Page(1, "\n".join(["same words here"] * 12))]
    cleaned, _ = chunker.clean_pages(pages)
    document_text = "\n".join(line.text for line in cleaned)

    chunks = chunk(pages, max_tokens=9, overlap_tokens=3)

    assert [c.index for c in chunks] == list(range(len(chunks)))
    assert all(document_text[c.char_start : c.char_end] == c.content for c in chunks)
    assert chunks[0].char_start < chunks[1].char_start


def test_no_text_gives_no_chunks() -> None:
    """Empty pages produce nothing."""
    assert chunk([Page(1, "")]) == []


def test_long_headings_are_shortened() -> None:
    """The heading fits the database column."""
    block = chunker.Block("SECTION " + "x" * 600, None, [])

    assert len(chunker.heading_for([block])) == chunker.MAX_HEADING_LENGTH


def test_split_clause_pieces_start_with_a_whole_sentence() -> None:
    """The overlap repeats the full previous sentence, even when it wraps across lines."""
    text = "\n".join(
        [
            "v. You must send the claim within",
            "30 days of discharge from the hospital.",
            "The documents listed below are",
            "needed to review your claim.",
            "Copies must be attested by the",
            "insurer who holds the originals.",
        ]
    )

    chunks = chunk([Page(1, text)], max_tokens=30, overlap_tokens=8)

    assert len(chunks) > 1
    sentence_starts = ("v. You must", "The documents", "Copies must")
    assert all(c.content.startswith(sentence_starts) for c in chunks)
    assert chunks[1].content.splitlines()[0] == chunks[0].content.splitlines()[-1]
    assert all(count_words(c.content) <= 30 for c in chunks)


def test_no_overlap_when_the_last_sentence_is_too_big() -> None:
    """A sentence over twice the overlap size is not repeated."""
    sentence = "this sentence has exactly nine words in it now."
    text = "\n".join([sentence] * 3)

    chunks = chunk([Page(1, text)], max_tokens=20, overlap_tokens=4)

    assert [c.content.count(sentence) for c in chunks] == [2, 1]


@pytest.mark.parametrize("overlap", [-1, 10, 25])
def test_overlap_must_be_less_than_half_the_chunk(overlap: int) -> None:
    """Invalid sizes are refused."""
    with pytest.raises(ValueError):
        chunk([Page(1, "text")], max_tokens=20, overlap_tokens=overlap)
