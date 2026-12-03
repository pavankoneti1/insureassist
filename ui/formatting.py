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
DECISION_LABELS = {
    "likely_covered": "✅ Likely covered",
    "not_covered": "❌ Not covered",
    "needs_review": "🔎 Needs human review",
}
TOOL_LABELS = {
    "search_policy": "Searched the policy",
    "get_policy_summary": "Read the policy summary",
    "check_waiting_period": "Checked a waiting period",
    "list_exclusions": "Looked through the exclusions",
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


def decision_label(decision: str) -> str:
    """The agent's decision in words, so it never relies on colour alone."""
    return DECISION_LABELS.get(decision, decision)


def clause_title(clause: dict) -> str:
    """The title of one cited clause, with its page or pages."""
    pages = f"pages {clause['pages']}" if "-" in clause["pages"] else f"page {clause['pages']}"
    return f"{clause['label'] or clause['id']}, {pages}"


def tool_call_line(call: dict) -> str:
    """One line of the agent's trace."""
    failed = "" if call["ok"] else " (failed)"
    return f"Step {call['step']}: {TOOL_LABELS.get(call['tool'], call['tool'])}{failed}"
