"""The claims triage agent: a plain loop that lets a model use tools until it can decide.

No framework hides the loop. Each pass is one "step":
  1. send the conversation so far to the model;
  2. if the model asks for tools, OUR code runs them and appends the results;
  3. if the model answers instead, check the answer and finish.
The loop can never run more than MAX_STEPS times, so it cannot run forever or burn quota.
"""

import json
import logging
import uuid
from enum import StrEnum
from typing import Protocol

from pydantic import BaseModel, ConfigDict, Field, ValidationError
from sqlalchemy.ext.asyncio import AsyncSession

from app.agent.tools import TOOL_DEFINITIONS, Clause, PolicyTools, ToolResult
from app.core.config import Settings
from app.llm import gateway
from app.observability import tracing
from app.rag import prompts
from app.rag.prompts import format_pages

# One step is one model call. The last one has no tools and must produce the answer.
MAX_STEPS = 6
# Models may ask for several tools at once. More than this in one step is refused.
MAX_TOOL_CALLS_PER_STEP = 4
MAX_REASONING_CHARACTERS = 2000
MAX_CITED_CLAUSES = 20

UNVERIFIED_WARNING = "Some cited clauses could not be verified and were removed."
NO_CITATION_WARNING = (
    "The agent cited no verifiable clause, so this needs a human to check the policy."
)
OUT_OF_STEPS_REASON = (
    "The agent could not reach a decision in the allowed number of steps. "
    "A human should review this claim against the policy."
)
TOO_MANY_CALLS_MESSAGE = (
    f"Only {MAX_TOOL_CALLS_PER_STEP} tool calls are allowed in one step. This call was skipped."
)

logger = logging.getLogger(__name__)


class Decision(StrEnum):
    """The agent's first opinion. A human always makes the final call."""

    LIKELY_COVERED = "likely_covered"
    NOT_COVERED = "not_covered"
    NEEDS_REVIEW = "needs_review"


class AgentVerdict(BaseModel):
    """The JSON the model writes when it is done. Checked before anything is trusted."""

    model_config = ConfigDict(extra="forbid")

    decision: Decision
    reasoning: str = Field(min_length=1, max_length=MAX_REASONING_CHARACTERS)
    cited_clauses: list[str] = Field(default_factory=list, max_length=MAX_CITED_CLAUSES)


class CitedClause(BaseModel):
    """A clause behind the decision, with what is needed to show it."""

    id: str
    label: str
    pages: str
    text: str


class ToolCallRecord(BaseModel):
    """One tool call, kept so a person can see how the agent reached its decision."""

    step: int
    tool: str
    arguments: str
    ok: bool


class TriageResult(BaseModel):
    """What the claims endpoint returns."""

    decision: Decision
    reasoning: str
    cited_clauses: list[CitedClause]
    tool_calls: list[ToolCallRecord]
    steps_used: int
    # Set when the result was made more cautious than the model's own answer.
    warning: str | None = None
    prompt_version: str = prompts.TRIAGE_PROMPT_VERSION


class ToolBox(Protocol):
    """What the loop needs from its tools. PolicyTools provides it; tests can fake it."""

    shown: dict[str, Clause]

    async def run(self, name: str, raw_arguments: str) -> ToolResult:
        """Run one tool and return its result."""


def clean_incident(incident: str) -> str:
    """Return the trimmed incident. Raises ValueError if it is empty or too long."""
    incident = incident.strip()
    if not incident or len(incident) > prompts.MAX_INCIDENT_CHARACTERS:
        raise ValueError(
            f"The incident description must have 1 to {prompts.MAX_INCIDENT_CHARACTERS} characters."
        )
    return incident


def extract_json_object(text: str) -> str:
    """Cut the JSON object out of a reply. Models sometimes wrap it in a code fence."""
    start, end = text.find("{"), text.rfind("}")
    return text[start : end + 1] if 0 <= start < end else text


def parse_verdict(text: str) -> tuple[AgentVerdict | None, str]:
    """Read the model's final answer. Returns (verdict, "") or (None, what was wrong)."""
    try:
        return AgentVerdict.model_validate_json(extract_json_object(text)), ""
    except ValidationError as error:
        found = error.errors(include_url=False, include_context=False, include_input=False)
        problems = "; ".join(
            f"{'.'.join(str(step) for step in problem['loc']) or 'reply'}: {problem['msg']}"
            for problem in found
        )
        return None, f"Your reply was not the required JSON object ({problems[:500]})."


def tool_message(call: gateway.ToolCall, content: str) -> dict[str, str]:
    """Wrap a tool's result as the message the model expects in reply to its call."""
    return {"role": "tool", "tool_call_id": call.id, "name": call.name, "content": content}


def build_result(
    verdict: AgentVerdict, shown: dict[str, Clause], records: list[ToolCallRecord], steps: int
) -> TriageResult:
    """Turn the model's verdict into a result, keeping only what can be verified.

    The model may cite only clauses a tool really showed it. A decision with no verifiable
    clause behind it is made cautious: "needs_review" is always safe, a guess is not.
    """
    cited_ids = list(dict.fromkeys(verdict.cited_clauses))
    cited = [
        CitedClause(
            id=clause.id,
            label=clause.label,
            pages=format_pages(clause.page_start, clause.page_end),
            text=clause.text,
        )
        for clause_id in cited_ids
        if (clause := shown.get(clause_id)) is not None
    ]
    warning = UNVERIFIED_WARNING if len(cited) < len(cited_ids) else None
    decision = verdict.decision
    if not cited and decision != Decision.NEEDS_REVIEW:
        decision, warning = Decision.NEEDS_REVIEW, NO_CITATION_WARNING
    return TriageResult(
        decision=decision,
        reasoning=verdict.reasoning,
        cited_clauses=cited,
        tool_calls=records,
        steps_used=steps,
        warning=warning,
    )


async def run_agent(tools: ToolBox, incident: str, settings: Settings) -> TriageResult:
    """Run the loop for one incident. Raises the gateway's errors if no model can answer."""
    # The conversation. It grows by one model turn, and one result per tool call, each step.
    messages: gateway.Messages = prompts.build_triage_messages(clean_incident(incident))
    records: list[ToolCallRecord] = []

    for step in range(1, MAX_STEPS + 1):
        is_last_step = step == MAX_STEPS
        if is_last_step:
            # No tools are offered, so the model can only answer. Without this the model
            # could spend every step reading and never decide.
            messages.append({"role": "user", "content": prompts.FINAL_STEP_MESSAGE})

        # STEP 1: ask the model. The tool list tells it what it may request.
        turn = await gateway.complete_with_tools(
            messages, [] if is_last_step else TOOL_DEFINITIONS, settings
        )
        messages.append(turn.as_message())
        logger.info(
            "agent step",
            extra={"step": step, "tool_calls": len(turn.tool_calls), "model": turn.model},
        )

        # STEP 2: the model asked for tools. It cannot run them itself: we do, and send each
        # result back under the id of the call it answers. Then the next pass begins.
        if turn.tool_calls and not is_last_step:
            for position, call in enumerate(turn.tool_calls):
                if position < MAX_TOOL_CALLS_PER_STEP:
                    with tracing.current_trace().span(
                        f"tool:{call.name}", {"arguments": call.arguments, "step": step}
                    ) as span:
                        result = await tools.run(call.name, call.arguments)
                        span.output = {"ok": result.ok, "characters": len(result.content)}
                else:
                    # Every call needs a reply, or the next request is malformed.
                    result = ToolResult(json.dumps({"error": TOO_MANY_CALLS_MESSAGE}), ok=False)
                record = ToolCallRecord(
                    step=step, tool=call.name, arguments=call.arguments, ok=result.ok
                )
                records.append(record)
                messages.append(tool_message(call, result.content))
            continue

        # STEP 3: the model answered in text. Trust nothing: parse and check it.
        verdict, problem = parse_verdict(turn.content or "")
        if verdict is not None:
            result = build_result(verdict, tools.shown, records, step)
            logger.info(
                "triage finished",
                extra={
                    "decision": result.decision,
                    "model_decision": verdict.decision,
                    "steps_used": step,
                    "tool_calls": len(records),
                    "cited": len(result.cited_clauses),
                    "prompt_version": prompts.TRIAGE_PROMPT_VERSION,
                },
            )
            return result
        if not is_last_step:
            # Tell the model what was wrong and let it try again; this costs a step.
            messages.append(prompts.build_correction_message([problem]))

    # Out of steps without a usable answer. Never invent a decision: hand it to a human.
    logger.warning("triage ran out of steps", extra={"tool_calls": len(records)})
    return TriageResult(
        decision=Decision.NEEDS_REVIEW,
        reasoning=OUT_OF_STEPS_REASON,
        cited_clauses=[],
        tool_calls=records,
        steps_used=MAX_STEPS,
        warning=OUT_OF_STEPS_REASON,
    )


async def triage_claim(
    database: AsyncSession, document_id: uuid.UUID, incident: str, settings: Settings
) -> TriageResult:
    """Triage one incident against one policy document."""
    trace = tracing.start_trace(
        "triage", incident, metadata={"document_id": str(document_id)}
    )
    result = await run_agent(PolicyTools(database, document_id, settings), incident, settings)
    trace.finish(
        result.decision,
        {
            "steps_used": result.steps_used,
            "tool_calls": len(result.tool_calls),
            "cited": [clause.id for clause in result.cited_clauses],
            "warning": result.warning,
        },
    )
    return result
