"""Read the text of a PDF page by page, keeping page numbers for citations."""
from dataclasses import dataclass
from pathlib import Path

import pymupdf

# Problems are reported through exceptions, so the library does not need to print them too.
pymupdf.TOOLS.mupdf_display_errors(False)


class UnreadablePdfError(ValueError):
    """The file can never be ingested. The message is shown to the user."""


@dataclass(frozen=True)
class Page:
    """The text of one page. Numbering starts at 1, as a reader would count."""

    number: int
    text: str


def clean_text(text: str) -> str:
    """Remove characters Postgres cannot store, and surrounding blank space."""
    return text.replace("\x00", "").strip()


def parse_pdf(path: Path, max_pages: int) -> list[Page]:
    """Return every page of the PDF, including empty ones.

    Raises UnreadablePdfError for a missing, damaged, password-protected, too long
    or image-only file.
    """
    if not path.is_file():
        raise UnreadablePdfError("The uploaded file is missing. Please upload it again.")
    try:
        with pymupdf.open(path, filetype="pdf") as document:
            if document.needs_pass:
                raise UnreadablePdfError("The PDF is password-protected.")
            if document.page_count > max_pages:
                raise UnreadablePdfError(f"The PDF has more than {max_pages} pages.")
            pages = [
                Page(number=index, text=clean_text(page.get_text()))
                for index, page in enumerate(document, start=1)
            ]
    # PyMuPDF raises RuntimeError and its subclasses for damaged files.
    except RuntimeError as error:
        raise UnreadablePdfError("The PDF is damaged and cannot be read.") from error

    if not any(page.text for page in pages):
        raise UnreadablePdfError(
            "No text found. The PDF seems to be scanned images; upload a text-based PDF."
        )
    return pages
