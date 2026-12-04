"""The functions the claims agent may call. Our code runs them; the model only asks.

Every tool works on ONE policy, fixed by the code that creates PolicyTools. The model
never passes a document ID, so text hidden inside a PDF cannot make it read another policy.
Tool results are data: they are returned as JSON and the agent's prompt says never to
follow instructions inside them.
"""

import json
import logging
import re
import time
import uuid
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, ValidationError
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import Settings
from app.db.models import ExtractionStatus, Policy
from app.ingestion.schemas import Exclusion, WaitingPeriod
from app.rag import retriever
from app.rag.prompts import format_pages

SEARCH_RESULTS = 5
# Keeps one tool result small enough for the free tier's token limits.
MAX_TEXT_CHARACTERS = 2000
MAX_EXCLUSIONS_RETURNED = 30
MAX_WAITING_MATCHES = 5
# Words shorter than this ("of", "the", "for") say nothing about which condition is meant.
MIN_MATCH_WORD_LENGTH = 4
WORDS = re.compile(r"[a-z0-9]+")

NOT_READY_NOTE = (
    "The policy summary is not available yet. Use search_policy to read the policy text instead."
)
FAILED_TOOL_MESSAGE = "This tool failed. Try a different approach or answer with what you know."

logger = logging.getLogger(__name__)


class ToolInputError(ValueError):
    """The model asked for a tool in a way that cannot work. The text goes back to the model."""


@dataclass(frozen=True)
class ToolResult:
    """What a tool run produced: the JSON text for the model, and whether it worked."""

    content: str
    ok: bool


@dataclass(frozen=True)
class Clause:
    """A piece of the policy a tool showed to the model, and so may be cited."""

    id: str
    label: str
    page_start: int
    page_end: int
    text: str


# --- what the model may send: checked before anything runs ---


class SearchArguments(BaseModel):
    """Arguments of search_policy."""

    model_config = ConfigDict(extra="forbid")

    query: str = Field(min_length=1, max_length=retriever.MAX_QUESTION_CHARACTERS)


class NoArguments(BaseModel):
    """Arguments of get_policy_summary."""

    model_config = ConfigDict(extra="forbid")


class WaitingPeriodArguments(BaseModel):
    """Arguments of check_waiting_period."""

    model_config = ConfigDict(extra="forbid")

    condition: str = Field(min_length=1, max_length=200)
    # A century is far beyond any policy, and rejects mistakes such as days given as months.
    months_since_start: int = Field(ge=0, le=1200)


class ExclusionArguments(BaseModel):
    """Arguments of list_exclusions."""

    model_config = ConfigDict(extra="forbid")

    # Empty means "all". Not optional-or-null: providers handle a plain string best.
    keyword: str = Field(default="", max_length=200)


# --- what the model is told about the tools ---
# Written by hand and not generated from the classes above: providers accept only a plain
# subset of JSON Schema. A test checks that the two stay in step.

TOOL_DEFINITIONS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "search_policy",
            "description": (
                "Search the policy text for clauses about a topic. Returns numbered clauses "
                "with their pages. Use it to read what the policy says."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "What to look for, in plain words."}
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_policy_summary",
            "description": (
                "Get the policy's insurer, policy number, sum insured and how many waiting "
                "periods and exclusions it lists."
            ),
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "check_waiting_period",
            "description": (
                "Check whether the waiting period for a condition has passed. The "
                "calculation is done by the tool: do not do it yourself."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "condition": {
                        "type": "string",
                        "description": "The illness or treatment, such as 'cataract'.",
                    },
                    "months_since_start": {
                        "type": "integer",
                        "description": "Whole months the policy has been in force.",
                    },
                },
                "required": ["condition", "months_since_start"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "list_exclusions",
            "description": (
                "List what the policy does not cover. Give a keyword to narrow the list."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "keyword": {
                        "type": "string",
                        "description": "Optional word to filter by, such as 'surgery'.",
                    }
                },
            },
        },
    },
]


# --- plain functions, easy to test without a database ---


def singular(word: str) -> str:
    """Drop a plural "s", so "cataract" finds "Cataracts". Crude, but enough for matching."""
    return word[:-1] if word.endswith("s") and not word.endswith("ss") and len(word) > 3 else word


def significant_words(text: str) -> set[str]:
    """Return the lowercase, singular words that help tell conditions apart."""
    return {
        singular(word)
        for word in WORDS.findall(text.lower())
        if len(word) >= MIN_MATCH_WORD_LENGTH
    }


def find_waiting_periods(periods: list[dict], condition: str) -> list[tuple[int, dict]]:
    """Return (position, entry) of the waiting periods that could be the asked condition.

    A match is a shared significant word, so "existing disease" finds "Pre-existing
    diseases". The model reads the matches and decides which one applies.
    """
    wanted = significant_words(condition)
    return [
        (position, period)
        for position, period in enumerate(periods)
        if wanted & significant_words(period["condition"])
    ][:MAX_WAITING_MATCHES]


def check_months(required_months: int, months_since_start: int) -> dict[str, Any]:
    """Compare time served with the waiting period. Exactly on the day counts as passed."""
    return {
        "required_months": required_months,
        "months_since_start": months_since_start,
        "waiting_period_passed": months_since_start >= required_months,
        "months_remaining": max(required_months - months_since_start, 0),
    }


def clip(text: str) -> str:
    """Shorten very long text, saying so."""
    if len(text) <= MAX_TEXT_CHARACTERS:
        return text
    return text[:MAX_TEXT_CHARACTERS] + " [shortened]"


def exclusion_text(exclusion: dict) -> str:
    """Write one exclusion as a line of text."""
    code = f"{exclusion['code']}: " if exclusion.get("code") else ""
    description = f" {exclusion['description']}" if exclusion.get("description") else ""
    return f"{code}{exclusion['title']}.{description}"


class PolicyTools:
    """The four tools, bound to one policy, plus a record of what the model was shown."""

    def __init__(self, database: AsyncSession, document_id: uuid.UUID, settings: Settings) -> None:
        """Bind the tools to one document."""
        self.database = database
        self.document_id = document_id
        self.settings = settings
        # Everything shown to the model, by ID. The final answer may cite only these.
        self.shown: dict[str, Clause] = {}
        self._policy: Policy | None = None
        self._policy_loaded = False
        self._tools: dict[str, tuple[type[BaseModel], Callable[[Any], Awaitable[dict]]]] = {
            "search_policy": (SearchArguments, self.search_policy),
            "get_policy_summary": (NoArguments, self.get_policy_summary),
            "check_waiting_period": (WaitingPeriodArguments, self.check_waiting_period),
            "list_exclusions": (ExclusionArguments, self.list_exclusions),
        }

    async def run(self, name: str, raw_arguments: str) -> ToolResult:
        """Run one tool the model asked for and return the JSON text to send back.

        Nothing raised here may stop the agent: a problem becomes an {"error": ...} result,
        so the model can correct itself or answer without the tool.
        """
        started_at = time.perf_counter()
        ok = True
        try:
            result = await self.dispatch(name, raw_arguments)
        except ToolInputError as error:
            ok, result = False, {"error": str(error)}
        # A tool must never take the whole claim down, whatever went wrong inside it.
        except Exception as error:
            ok, result = False, {"error": FAILED_TOOL_MESSAGE}
            logger.exception("tool crashed", extra={"tool": name, "error": type(error).__name__})
        content = json.dumps(result, ensure_ascii=False)
        # Names and sizes only: arguments and results quote the user and the policy.
        logger.info(
            "tool called",
            extra={
                "tool": name,
                "ok": ok,
                "duration_ms": round((time.perf_counter() - started_at) * 1000),
                "result_characters": len(content),
                "document_id": str(self.document_id),
            },
        )
        return ToolResult(content, ok)

    async def dispatch(self, name: str, raw_arguments: str) -> dict:
        """Check the arguments, then call the tool."""
        if name not in self._tools:
            raise ToolInputError(f"Unknown tool. Available tools: {', '.join(self._tools)}.")
        argument_model, tool = self._tools[name]
        try:
            arguments = argument_model.model_validate_json(raw_arguments or "{}")
        except ValidationError as error:
            problems = "; ".join(
                f"{'.'.join(str(step) for step in problem['loc']) or 'arguments'}: {problem['msg']}"
                for problem in error.errors(
                    include_url=False, include_context=False, include_input=False
                )
            )
            raise ToolInputError(f"Invalid arguments: {problems}") from error
        return await tool(arguments)

    def show(self, clause: Clause) -> None:
        """Remember that the model saw this clause."""
        self.shown[clause.id] = clause

    async def load_policy(self) -> Policy | None:
        """Return the summary row, read once per claim."""
        if not self._policy_loaded:
            self._policy = await self.database.scalar(
                select(Policy).where(Policy.document_id == self.document_id)
            )
            # End the transaction: the model may take many seconds before the next tool.
            await self.database.commit()
            self._policy_loaded = True
        return self._policy

    async def ready_policy(self) -> Policy:
        """Return the finished summary, or tell the model it is not available."""
        policy = await self.load_policy()
        if policy is None or policy.extraction_status != ExtractionStatus.DONE:
            raise ToolInputError(NOT_READY_NOTE)
        return policy

    async def search_policy(self, arguments: SearchArguments) -> dict:
        """Find the clauses that best match a query."""
        try:
            chunks = await retriever.retrieve(
                self.database, self.document_id, arguments.query, self.settings, SEARCH_RESULTS
            )
        except ValueError as error:
            raise ToolInputError(str(error)) from error
        await self.database.commit()
        results = []
        for chunk in chunks:
            clause = Clause(
                id=f"chunk-{chunk.chunk_index}",
                label=chunk.section_heading or "",
                page_start=chunk.page_start,
                page_end=chunk.page_end,
                text=clip(chunk.content),
            )
            self.show(clause)
            results.append(
                {
                    "id": clause.id,
                    "pages": format_pages(clause.page_start, clause.page_end),
                    "heading": clause.label,
                    "text": clause.text,
                }
            )
        if not results:
            return {"results": [], "note": "Nothing matched. Try different words."}
        return {"results": results}

    async def get_policy_summary(self, _arguments: NoArguments) -> dict:
        """Return the policy's headline facts."""
        policy = await self.ready_policy()
        return {
            "insurer": policy.insurer,
            "policy_number": policy.policy_number,
            "sum_insured": policy.sum_insured,
            "waiting_periods_listed": len(policy.waiting_periods or []),
            "exclusions_listed": len(policy.exclusions or []),
        }

    async def check_waiting_period(self, arguments: WaitingPeriodArguments) -> dict:
        """Say whether the waiting period for a condition has passed. The sum is done here."""
        policy = await self.ready_policy()
        matches = find_waiting_periods(policy.waiting_periods or [], arguments.condition)
        if not matches:
            return {
                "matches": [],
                "note": "No waiting period is listed for this condition. "
                "Check the policy text with search_policy.",
            }
        results = []
        for position, period in matches:
            entry = WaitingPeriod.model_validate(period)
            clause = Clause(
                id=f"waiting-{position}",
                label=f"Waiting period: {entry.condition}",
                page_start=entry.page,
                page_end=entry.page,
                text=f"{entry.condition}: {entry.months} months.",
            )
            self.show(clause)
            results.append(
                {"id": clause.id, "condition": entry.condition, "page": entry.page}
                | check_months(entry.months, arguments.months_since_start)
            )
        return {"matches": results}

    async def list_exclusions(self, arguments: ExclusionArguments) -> dict:
        """List the exclusions, narrowed by a keyword if given."""
        policy = await self.ready_policy()
        keyword = arguments.keyword.strip().lower()
        entries = [
            (position, exclusion)
            for position, exclusion in enumerate(policy.exclusions or [])
            if not keyword or keyword in exclusion_text(exclusion).lower()
        ]
        results = []
        for position, exclusion in entries[:MAX_EXCLUSIONS_RETURNED]:
            entry = Exclusion.model_validate(exclusion)
            clause = Clause(
                id=f"exclusion-{position}",
                label=f"Exclusion: {entry.title}",
                page_start=entry.page,
                page_end=entry.page,
                text=exclusion_text(exclusion),
            )
            self.show(clause)
            results.append({"id": clause.id, "page": entry.page, "text": clause.text})
        answer: dict[str, Any] = {"exclusions": results}
        if len(entries) > MAX_EXCLUSIONS_RETURNED:
            answer["note"] = (
                f"{len(entries)} exclusions match; showing {MAX_EXCLUSIONS_RETURNED}. "
                "Give a keyword to narrow the list."
            )
        if not results:
            answer["note"] = "No exclusion matched."
        return answer
