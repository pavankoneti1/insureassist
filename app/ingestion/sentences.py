"""Turn the visual lines of a PDF into whole sentences, so chunks are cut between them."""
import re
from collections.abc import Iterator
from dataclasses import dataclass

from app.ingestion.tokenizer import TokenCounter

SECTION_HEADING = re.compile(r"^SECTION\b")
# The start of a list item: "d)", "vi.", "12." or a bullet.
LIST_ITEM_START = re.compile(r"^(\(?([a-z]|[ivxl]{1,5}|\d{1,3})[.)]|[•▪●])\s")
# A possible sentence break inside a line: punctuation, a space, then a capital or bracket.
SENTENCE_BREAK = re.compile(r"(?<=[.?!])\s+(?=[A-Z(])")
# Full stops that do not end a sentence.
ABBREVIATIONS = frozenset(
    "co. dr. e.g. etc. i.e. ltd. mr. mrs. ms. no. nos. pvt. rs. st. viz. vs. w.e.f.".split()
)
LIST_MARKER_WORD = re.compile(r"^\(?([a-zA-Z]|[ivxlIVXL]{1,5}|\d{1,3})\.$")
CLOSING_CHARACTERS = ")\"'”’"


@dataclass(frozen=True)
class Line:
    """A piece of text, the pages it covers and its size."""

    text: str
    page: int
    tokens: int = 0
    # Set only when the text continues onto a later page.
    end_page: int | None = None

    @property
    def last_page(self) -> int:
        """The page on which the text ends."""
        return self.end_page or self.page


def ends_with_abbreviation(text: str) -> bool:
    """Say whether the final full stop belongs to an abbreviation or a list marker."""
    words = text.split()
    if not words:
        return False
    return words[-1].lower() in ABBREVIATIONS or bool(LIST_MARKER_WORD.match(words[-1]))


def ends_sentence(text: str) -> bool:
    """Say whether a sentence, list item or heading is complete at the end of the text."""
    stripped = text.rstrip(CLOSING_CHARACTERS)
    if stripped.endswith((":", ";", "?", "!")):
        return True
    return stripped.endswith(".") and not ends_with_abbreviation(stripped)


def split_sentences(text: str) -> list[str]:
    """Split one line wherever a new sentence starts inside it."""
    pieces: list[str] = []
    start = 0
    for found in SENTENCE_BREAK.finditer(text):
        head = text[start : found.start()]
        if not ends_with_abbreviation(head):
            pieces.append(head)
            start = found.end()
    pieces.append(text[start:])
    return pieces


def split_long_line(line: Line, limit: int, count_tokens: TokenCounter) -> Iterator[Line]:
    """Break text that is bigger than the limit between words."""
    words: list[str] = []
    size = 0
    for word in line.text.split():
        word_size = count_tokens(word)
        if words and size + word_size > limit:
            yield Line(" ".join(words), line.page, size)
            words, size = [], 0
        words.append(word)
        size += word_size
    if words:
        yield Line(" ".join(words), line.page, size)


def build_sentence(parts: list[Line], limit: int, count_tokens: TokenCounter) -> Iterator[Line]:
    """Join the parts of one sentence.

    A "sentence" over the limit is usually a table or a very long legal clause. Its
    original lines are kept instead, so it can still be cut at a line end.
    """
    text = " ".join(part.text for part in parts)
    size = count_tokens(text)
    if size <= limit:
        yield Line(text, parts[0].page, size, parts[-1].page)
        return
    for part in parts:
        part_size = count_tokens(part.text)
        if part_size > limit:
            yield from split_long_line(part, limit, count_tokens)
        else:
            yield Line(part.text, part.page, part_size)


def join_into_sentences(lines: list[Line], limit: int, count_tokens: TokenCounter) -> list[Line]:
    """Return the same text as one measured entry per sentence, none bigger than the limit."""
    sentences: list[Line] = []
    parts: list[Line] = []
    for line in lines:
        for piece in split_sentences(line.text):
            if parts and LIST_ITEM_START.match(piece):
                sentences.extend(build_sentence(parts, limit, count_tokens))
                parts = []
            parts.append(Line(piece, line.page))
            if ends_sentence(piece) or SECTION_HEADING.match(piece):
                sentences.extend(build_sentence(parts, limit, count_tokens))
                parts = []
    if parts:
        sentences.extend(build_sentence(parts, limit, count_tokens))
    return sentences
