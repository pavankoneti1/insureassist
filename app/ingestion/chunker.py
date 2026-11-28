"""Split a policy into clause-sized chunks, keeping pages and headings for citations."""
import re
from collections import Counter
from collections.abc import Iterator
from dataclasses import dataclass, replace

from app.ingestion.parser import Page
from app.ingestion.sentences import SECTION_HEADING, Line, join_into_sentences
from app.ingestion.tokenizer import TokenCounter

# bge-small reads at most 512 tokens; 400 leaves room for its special tokens and a heading.
MAX_TOKENS = 400
OVERLAP_TOKENS = 60

# Headers and footers sit within this many lines of the top or bottom of a page.
EDGE_LINES = 8
MIN_PAGES_TO_DETECT_REPEATS = 3
MAX_HEADING_LENGTH = 500

# "39. Post-hospitalization Medical Expenses:" or "4.2 Waiting Period"
CLAUSE_HEADING = re.compile(r"^\d{1,3}(\.\d{1,2})*[.)]?\s+[A-Z]")
MAX_CLAUSE_HEADING_LENGTH = 100
# A bullet or number that the PDF placed on its own line, such as "a." or "iv)".
LONE_LIST_MARKER = re.compile(r"^(\(?([a-z]|[ivxl]{1,5}|[A-Z]|\d{1,3})[.)]|[•▪●])$")


@dataclass(frozen=True)
class Block:
    """A heading and the lines under it."""

    section: str | None
    clause: str | None
    lines: list[Line]

    @property
    def tokens(self) -> int:
        """Size of the whole block."""
        return sum(line.tokens for line in self.lines)


@dataclass(frozen=True)
class Chunk:
    """A searchable piece of the document."""

    index: int
    page_start: int
    page_end: int
    section_heading: str | None
    content: str
    # Position within the cleaned document text (one sentence per line).
    char_start: int
    char_end: int


def page_lines(page: Page) -> list[str]:
    """Return the page's non-blank lines without surrounding spaces."""
    return [line.strip() for line in page.text.splitlines() if line.strip()]


def edge_positions(line_count: int) -> set[int]:
    """Positions close enough to the top or bottom to be a header or footer."""
    return set(range(min(EDGE_LINES, line_count))) | set(
        range(max(line_count - EDGE_LINES, 0), line_count)
    )


def find_repeated_edge_lines(pages: list[list[str]]) -> set[str]:
    """Find lines that appear at the top or bottom of more than half of the pages."""
    if len(pages) < MIN_PAGES_TO_DETECT_REPEATS:
        return set()
    counts = Counter(
        line
        for lines in pages
        for line in {lines[position] for position in edge_positions(len(lines))}
    )
    # Very short lines such as "a." are list markers, not headers.
    return {line for line, count in counts.items() if count > len(pages) / 2 and len(line) > 3}


def remove_lines_at_edges(lines: list[str], unwanted: set[str]) -> list[str]:
    """Drop unwanted lines, but only where headers and footers sit."""
    edges = edge_positions(len(lines))
    return [
        line for position, line in enumerate(lines) if position not in edges or line not in unwanted
    ]


def join_list_markers(lines: list[str]) -> list[str]:
    """Put a lone "a." back in front of its sentence."""
    joined: list[str] = []
    marker = ""
    for line in lines:
        if LONE_LIST_MARKER.match(line):
            marker = f"{marker} {line}".strip()
            continue
        joined.append(f"{marker} {line}".strip())
        marker = ""
    if marker:
        joined.append(marker)
    return joined


def clean_pages(pages: list[Page]) -> tuple[list[Line], set[str]]:
    """Return the document's lines without headers and footers, plus what was removed."""
    raw_pages = [page_lines(page) for page in pages]
    repeated = find_repeated_edge_lines(raw_pages)
    kept = [remove_lines_at_edges(lines, repeated) for lines in raw_pages]
    # A document made only of repeated lines is real content, not headers.
    if not any(kept):
        kept, repeated = raw_pages, set()
    lines = [
        Line(text, page.number)
        for page, page_text in zip(pages, kept, strict=True)
        for text in join_list_markers(page_text)
    ]
    return lines, repeated


def group_into_blocks(lines: list[Line]) -> list[Block]:
    """Start a new block at every section or clause heading."""
    blocks: list[Block] = []
    section: str | None = None
    for line in lines:
        is_section = bool(SECTION_HEADING.match(line.text))
        is_clause = len(line.text) <= MAX_CLAUSE_HEADING_LENGTH and bool(
            CLAUSE_HEADING.match(line.text)
        )
        if is_section:
            section = line.text
        if is_section or is_clause or not blocks:
            blocks.append(Block(section, line.text if is_clause else None, [line]))
        else:
            blocks[-1].lines.append(line)
    return blocks


def split_with_overlap(
    lines: list[Line], max_tokens: int, overlap_tokens: int
) -> Iterator[list[Line]]:
    """Cut a long block into windows that repeat the last sentences of the previous one.

    Whole sentences are repeated, up to overlap_tokens in total. The last sentence may be
    up to twice that size, because a cut sentence would be useless as context.
    """
    start = 0
    while start < len(lines):
        end, size = start, 0
        while end < len(lines) and (end == start or size + lines[end].tokens <= max_tokens):
            size += lines[end].tokens
            end += 1
        yield lines[start:end]
        if end == len(lines):
            return
        # Step back over whole sentences for the overlap, always moving forward overall.
        next_start, overlap = end, 0
        while next_start - 1 > start:
            size = lines[next_start - 1].tokens
            limit = 2 * overlap_tokens if next_start == end else overlap_tokens
            if overlap + size > limit:
                break
            next_start -= 1
            overlap += size
        start = next_start


def heading_for(blocks: list[Block]) -> str | None:
    """Name a chunk for citations: its section and the clause it starts with."""
    section = blocks[0].section
    clause = blocks[0].clause
    # A block holding only the section title says nothing, so the next block names the chunk.
    # A clause further down is not used: it would mislabel the text before it.
    if clause is None and len(blocks) > 1 and len(blocks[0].lines) == 1:
        clause = blocks[1].clause
    names = [section, clause if clause != section else None]
    return " > ".join(name for name in names if name)[:MAX_HEADING_LENGTH] or None


def joined_chunk(blocks: list[Block]) -> tuple[str | None, list[Line]]:
    """Merge neighbouring blocks into one heading and list of lines."""
    return heading_for(blocks), [line for block in blocks for line in block.lines]


def pack_blocks(
    blocks: list[Block], max_tokens: int, overlap_tokens: int
) -> Iterator[tuple[str | None, list[Line]]]:
    """Keep each clause whole where it fits, joining small neighbours in the same section."""
    pending: list[Block] = []
    for block in blocks:
        size = sum(waiting.tokens for waiting in pending)
        if pending and (
            block.section != pending[0].section or size + block.tokens > max_tokens
        ):
            yield joined_chunk(pending)
            pending = []
        if block.tokens <= max_tokens:
            pending.append(block)
            continue
        for window in split_with_overlap(block.lines, max_tokens, overlap_tokens):
            yield heading_for([block]), window
    if pending:
        yield joined_chunk(pending)


def chunk_pages(
    pages: list[Page],
    count_tokens: TokenCounter,
    max_tokens: int = MAX_TOKENS,
    overlap_tokens: int = OVERLAP_TOKENS,
) -> tuple[list[Chunk], set[str]]:
    """Turn pages into chunks. Also returns the header and footer lines that were removed."""
    if not 0 <= 2 * overlap_tokens < max_tokens:
        raise ValueError("overlap_tokens must be at least 0 and less than half of max_tokens")
    cleaned, removed = clean_pages(pages)
    # A sentence leaves room for the largest overlap, so every window can still move forward.
    sentence_limit = max_tokens - 2 * overlap_tokens
    # Headings are found on the original lines first, then each block becomes sentences.
    blocks = [
        replace(block, lines=join_into_sentences(block.lines, sentence_limit, count_tokens))
        for block in group_into_blocks(cleaned)
    ]

    # Where each sentence starts in the joined text. Keyed by identity: equal ones can repeat.
    offsets: dict[int, int] = {}
    position = 0
    for line in (line for block in blocks for line in block.lines):
        offsets[id(line)] = position
        position += len(line.text) + 1

    chunks = [
        Chunk(
            index=index,
            page_start=window[0].page,
            page_end=window[-1].last_page,
            section_heading=heading,
            content="\n".join(line.text for line in window),
            char_start=offsets[id(window[0])],
            char_end=offsets[id(window[-1])] + len(window[-1].text),
        )
        for index, (heading, window) in enumerate(
            pack_blocks(blocks, max_tokens, overlap_tokens)
        )
    ]
    return chunks, removed
