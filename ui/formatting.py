"""Text preparation for the chat screen."""
import re

# Characters Markdown treats as instructions. Answers and policy text are shown as plain text,
# so a document or model reply cannot add links, remote images or formatting.
MARKDOWN_CHARACTERS = re.compile(r"([\\`*_{}\[\]()<>#+\-.!|~$:])")
STATUS_LABELS = {
    "queued": "⏳ Waiting",
    "processing": "⚙️ Processing",
    "ready": "✅ Ready",
    "failed": "❌ Failed",
}


def escape_markdown(text: str) -> str:
    """Make text display exactly as written, keeping its line breaks."""
    escaped = MARKDOWN_CHARACTERS.sub(r"\\\1", text)
    # Two trailing spaces are a Markdown line break.
    return escaped.replace("\n", "  \n")


def status_label(status: str) -> str:
    """A short, readable status."""
    return STATUS_LABELS.get(status, status)


def source_title(citation: dict) -> str:
    """The title of one expandable source."""
    start, end = citation["page_start"], citation["page_end"]
    pages = f"page {start}" if start == end else f"pages {start}-{end}"
    return f"[{citation['number']}] {citation['filename']}, {pages}"
