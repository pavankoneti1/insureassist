"""The sample policy used by the CI gate: written as plain text, turned into a PDF on demand.

The real insurer PDFs are copyrighted and kept out of the repository, so the gate uses a small
invented policy instead. Keeping it as text makes changes reviewable; the PDF is built fresh.
"""

from pathlib import Path

import pymupdf

CI_DIRECTORY = Path(__file__).parent / "ci"
POLICY_TEXT = CI_DIRECTORY / "sample_policy.txt"
QUESTIONS = CI_DIRECTORY / "questions.jsonl"
BASELINE = CI_DIRECTORY / "baseline.json"
PDF_NAME = "acme-secure-sample-policy.pdf"
PAGE_BREAK = "=== PAGE ==="
# A4 in points, with a margin that keeps every line on the page.
PAGE_WIDTH, PAGE_HEIGHT, MARGIN = 595, 842, 50
FONT_SIZE = 10


class PageOverflowError(ValueError):
    """The text of one page does not fit on it, so a later page's number would shift."""


def read_pages(text_path: Path = POLICY_TEXT) -> list[str]:
    """Split the policy text into pages at each page-break line."""
    text = text_path.read_text(encoding="utf-8")
    return [page.strip() for page in text.split(PAGE_BREAK) if page.strip()]


def build_pdf(pdf_path: Path, text_path: Path = POLICY_TEXT) -> Path:
    """Write the policy as a PDF with one page per text block, and return its path."""
    area = pymupdf.Rect(MARGIN, MARGIN, PAGE_WIDTH - MARGIN, PAGE_HEIGHT - MARGIN)
    with pymupdf.open() as document:
        for number, text in enumerate(read_pages(text_path), start=1):
            page = document.new_page(width=PAGE_WIDTH, height=PAGE_HEIGHT)
            # A negative result means some text did not fit.
            if page.insert_textbox(area, text, fontsize=FONT_SIZE, fontname="helv") < 0:
                raise PageOverflowError(f"Page {number} of the sample policy is too long.")
        pdf_path.parent.mkdir(parents=True, exist_ok=True)
        document.save(pdf_path)
    return pdf_path
