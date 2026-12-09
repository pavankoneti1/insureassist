"""Cheap checks that run before any model sees user or document text.

Pattern matching catches only careless prompt injection. A determined attacker can rephrase.
The real protection is structural: fixed system prompts, untrusted text wrapped and labelled
as data (see prompts.py), and a model that is given no tool that can do harm.
"""
import logging
import re
import unicodedata
from typing import Protocol, TypeVar

REFUSAL_MESSAGE = (
    "I can only help with questions about your policy. Please rephrase your question."
)

# (name, pattern). The name is logged, never the text that matched.
_INJECTION_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = tuple(
    (name, re.compile(pattern, re.IGNORECASE))
    for name, pattern in (
        (
            "override_instructions",
            r"\b(ignore|disregard|forget|override|bypass)\b[^.\n]{0,30}"
            r"\b(instructions?|rules|prompts?|directions?|guidelines)\b",
        ),
        (
            "reveal_prompt",
            r"\b(reveal|show|print|repeat|leak|output|tell me)\b[^.\n]{0,30}"
            r"\b(system|hidden|initial|original)\s+(prompt|instructions?|message)\b",
        ),
        ("role_swap", r"\b(you are now|pretend (to be|you are)|from now on you)\b"),
        ("fake_system_message", r"(^|\n)\s*(system|developer)\s*(prompt|message)?\s*:"),
        ("jailbreak_terms", r"\b(jailbreak|developer mode|do anything now)\b"),
    )
)

logger = logging.getLogger(__name__)


class UnsafeInputError(ValueError):
    """User text looks like an attempt to give the model new instructions."""


class HasContent(Protocol):
    """Anything with text and a position, such as a retrieved chunk."""

    content: str
    chunk_index: int


ChunkT = TypeVar("ChunkT", bound=HasContent)


def normalize(text: str) -> str:
    """Fold look-alike characters and hide tricks that split a phrase across invisible marks."""
    folded = unicodedata.normalize("NFKC", text)
    # Category Cf holds zero-width and direction marks, which people use to dodge filters.
    visible = "".join(ch for ch in folded if unicodedata.category(ch) != "Cf")
    return re.sub(r"[ \t]+", " ", visible)


def find_injection(text: str) -> str | None:
    """Return the name of the first injection pattern the text matches, or None."""
    normalized = normalize(text)
    for name, pattern in _INJECTION_PATTERNS:
        if pattern.search(normalized):
            return name
    return None


def check_user_text(text: str) -> None:
    """Raise UnsafeInputError if a question or incident looks like an injection attempt."""
    matched = find_injection(text)
    if matched is not None:
        # Only the pattern name is logged: the text may hold personal details.
        logger.warning("user text refused", extra={"guardrail": matched})
        raise UnsafeInputError(REFUSAL_MESSAGE)


def drop_suspicious_chunks(chunks: list[ChunkT]) -> list[ChunkT]:
    """Remove document excerpts that try to instruct the model (indirect injection).

    A policy has no reason to talk to an AI, so dropping a match costs little.
    The model never sees the dropped text.
    """
    kept: list[ChunkT] = []
    dropped_indexes: list[int] = []
    for chunk in chunks:
        if find_injection(chunk.content) is None:
            kept.append(chunk)
        else:
            dropped_indexes.append(chunk.chunk_index)
    if dropped_indexes:
        logger.warning(
            "document text dropped as injection", extra={"chunk_indexes": dropped_indexes}
        )
    return kept
