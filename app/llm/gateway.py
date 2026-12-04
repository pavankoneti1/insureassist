"""The only place that calls a language model: streaming, timeouts, retries and fallback."""
import asyncio
import logging
import time
from collections.abc import AsyncIterator, Awaitable, Callable
from dataclasses import dataclass
from datetime import datetime
from typing import Any, TypeVar

import litellm
from pydantic import BaseModel

from app.core.config import Settings
from app.observability import tracing

# Low randomness: policy answers should be factual and repeatable.
TEMPERATURE = 0.1
# Includes the hidden "thinking" tokens that some models spend before answering.
MAX_OUTPUT_TOKENS = 2048
RETRIES_PER_MODEL = 1
COMPLETE_FINISH_REASONS = (None, "stop")

litellm.suppress_debug_info = True
# Its debug messages contain prompts, which must stay out of our logs.
litellm_logger = logging.getLogger("LiteLLM")
litellm_logger.setLevel(logging.WARNING)
# Without its own handler, each warning appears once, in our JSON format.
litellm_logger.handlers.clear()

logger = logging.getLogger(__name__)

QUOTA_STATUS_CODE = 429

# Values are not only strings: an assistant message may carry tool calls, and a tool
# message carries the id of the call it answers.
Messages = list[dict[str, Any]]
ToolDefinitions = list[dict[str, Any]]
Result = TypeVar("Result")


class LLMUnavailableError(RuntimeError):
    """No model produced any text."""


class LLMQuotaExhaustedError(LLMUnavailableError):
    """Every model refused because its rate limit or daily quota is used up.

    A subclass of LLMUnavailableError, so existing handlers keep working. Background jobs
    catch it first: waiting and trying again later can succeed, unlike other failures.
    """


class LLMInterruptedError(RuntimeError):
    """The reply stopped part way. The text received so far is incomplete."""


@dataclass(frozen=True)
class ToolCall:
    """One function the model asks us to run."""

    id: str
    name: str
    # The raw JSON text. Models sometimes write invalid JSON, so the caller parses it.
    arguments: str


@dataclass(frozen=True)
class AssistantTurn:
    """What a model said in one step: text, tool calls, or both."""

    content: str | None
    tool_calls: list[ToolCall]
    model: str

    def as_message(self) -> dict[str, Any]:
        """Return this turn in the message format, to be added to the conversation."""
        message: dict[str, Any] = {"role": "assistant", "content": self.content}
        if self.tool_calls:
            message["tool_calls"] = [
                {
                    "id": call.id,
                    "type": "function",
                    "function": {"name": call.name, "arguments": call.arguments},
                }
                for call in self.tool_calls
            ]
        return message


def is_quota_error(error: Exception) -> bool:
    """Tell whether a provider error means "limit reached" and not "something broke"."""
    return (
        isinstance(error, litellm.RateLimitError)
        or getattr(error, "status_code", None) == QUOTA_STATUS_CODE
    )


def unavailable_error(failed_on_quota: list[bool]) -> LLMUnavailableError:
    """Build the error for "no model answered", given why each tried model failed."""
    if failed_on_quota and all(failed_on_quota):
        return LLMQuotaExhaustedError(
            "The language models' daily limit is reached. Please try again later."
        )
    return LLMUnavailableError("No language model could answer. Please try again shortly.")


@dataclass(frozen=True)
class ModelChoice:
    """A model and the key needed to call it."""

    name: str
    api_key: str


def available_models(settings: Settings) -> list[ModelChoice]:
    """Return the primary then the fallback model, leaving out any without a key."""
    configured = (
        (settings.primary_model, settings.gemini_api_key),
        (settings.fallback_model, settings.groq_api_key),
    )
    return [ModelChoice(name, key.get_secret_value()) for name, key in configured if key]


async def stream_model(
    model: ModelChoice, messages: Messages, timeout: float
) -> AsyncIterator[str]:
    """Yield one model's reply piece by piece and log how it went."""
    started_at = time.perf_counter()
    started_wall = tracing.now()
    response = await asyncio.wait_for(
        litellm.acompletion(
            model=model.name,
            api_key=model.api_key,
            messages=messages,
            temperature=TEMPERATURE,
            max_tokens=MAX_OUTPUT_TOKENS,
            timeout=timeout,
            num_retries=RETRIES_PER_MODEL,
            stream=True,
            stream_options={"include_usage": True},
            # Skip settings a provider does not support instead of failing.
            drop_params=True,
        ),
        timeout,
    )
    usage = None
    finish_reason = None
    written: list[str] = []
    pieces = aiter(response)
    while True:
        try:
            # A stream that goes silent must not hang the user's request.
            chunk = await asyncio.wait_for(anext(pieces), timeout)
        except StopAsyncIteration:
            break
        usage = getattr(chunk, "usage", None) or usage
        if not chunk.choices:
            continue
        finish_reason = chunk.choices[0].finish_reason or finish_reason
        if text := chunk.choices[0].delta.content:
            written.append(text)
            yield text

    log_reply_finished(model, started_at, usage, finish_reason)
    trace_generation(model, messages, "".join(written), started_wall, usage, finish_reason)
    if finish_reason not in COMPLETE_FINISH_REASONS:
        raise LLMInterruptedError(f"The reply was cut off ({finish_reason}).")


def log_reply_finished(
    model: ModelChoice, started_at: float, usage: object, finish_reason: str | None
) -> None:
    """Log how a model call went. Only counts and timings, never the question or answer."""
    logger.info(
        "llm reply finished",
        extra={
            "model": model.name,
            "duration_ms": round((time.perf_counter() - started_at) * 1000),
            "prompt_tokens": getattr(usage, "prompt_tokens", None),
            "completion_tokens": getattr(usage, "completion_tokens", None),
            "finish_reason": finish_reason,
        },
    )


def estimate_cost(
    model_name: str, prompt_tokens: int | None, completion_tokens: int | None
) -> float | None:
    """Return the list-price cost of a call in US dollars, or None if the price is unknown.

    The free tiers charge nothing; this is what the same call would cost on a paid plan.
    """
    if prompt_tokens is None or completion_tokens is None:
        return None
    try:
        prompt_cost, completion_cost = litellm.cost_per_token(
            model=model_name, prompt_tokens=prompt_tokens, completion_tokens=completion_tokens
        )
    except Exception:  # noqa: BLE001 - an unpriced model must not break a call
        return None
    return prompt_cost + completion_cost


def trace_generation(
    model: ModelChoice,
    messages: Messages,
    output: Any,
    started_at: datetime,
    usage: object,
    finish_reason: str | None,
) -> None:
    """Record one model call in the current trace: model, tokens, cost, latency."""
    prompt_tokens = getattr(usage, "prompt_tokens", None)
    completion_tokens = getattr(usage, "completion_tokens", None)
    tracing.current_trace().generation(
        "llm_call",
        model.name,
        messages,
        output,
        started_at,
        tracing.now(),
        prompt_tokens,
        completion_tokens,
        estimate_cost(model.name, prompt_tokens, completion_tokens),
        {"finish_reason": finish_reason},
    )


async def stream_reply(messages: Messages, settings: Settings) -> AsyncIterator[str]:
    """Stream a reply, switching to the fallback model if the first one gives nothing.

    Once any text has been sent there is no switching: a second model would write a
    different answer. Raises LLMUnavailableError (LLMQuotaExhaustedError if every model
    hit its limit) or LLMInterruptedError.
    """
    failed_on_quota: list[bool] = []
    for model in available_models(settings):
        has_text = False
        try:
            async for text in stream_model(model, messages, settings.llm_timeout_seconds):
                has_text = True
                yield text
        # Providers fail in many ways; each of them should lead to the next model.
        except Exception as error:
            logger.warning(
                "llm call failed",
                extra={"model": model.name, "error": type(error).__name__, "partial": has_text},
            )
            if has_text:
                raise LLMInterruptedError("The reply stopped before it was complete.") from error
            failed_on_quota.append(is_quota_error(error))
        else:
            if has_text:
                return
            logger.warning("llm reply was empty", extra={"model": model.name})
            failed_on_quota.append(False)
    raise unavailable_error(failed_on_quota)


async def first_successful_reply(
    settings: Settings, attempt: Callable[[ModelChoice], Awaitable[Result | None]]
) -> Result:
    """Try each model in order and return the first usable result.

    `attempt` returns None for an unusable (empty or cut-off) reply. Unlike a stream, a
    whole reply is only returned when complete, so falling back is always safe.
    """
    failed_on_quota: list[bool] = []
    for model in available_models(settings):
        try:
            result = await attempt(model)
        # Providers fail in many ways; each of them should lead to the next model.
        except Exception as error:
            logger.warning(
                "llm call failed", extra={"model": model.name, "error": type(error).__name__}
            )
            failed_on_quota.append(is_quota_error(error))
            continue
        if result is not None:
            return result
        logger.warning("llm reply was unusable", extra={"model": model.name})
        failed_on_quota.append(False)
    raise unavailable_error(failed_on_quota)


def describe_reply(choice: Any) -> dict[str, Any]:
    """Summarise a model reply for a trace: its text and the tools it asked for."""
    calls = [
        {"name": call.function.name, "arguments": call.function.arguments}
        for call in choice.message.tool_calls or []
    ]
    return {"content": choice.message.content, "tool_calls": calls}


async def request_whole_reply(
    model: ModelChoice,
    messages: Messages,
    timeout: float,
    max_tokens: int = MAX_OUTPUT_TOKENS,
    **options: Any,
) -> Any:
    """Call one model without streaming and return its first choice, or None if unusable."""
    started_at = time.perf_counter()
    started_wall = tracing.now()
    response = await asyncio.wait_for(
        litellm.acompletion(
            model=model.name,
            api_key=model.api_key,
            messages=messages,
            temperature=TEMPERATURE,
            max_tokens=max_tokens,
            timeout=timeout,
            num_retries=RETRIES_PER_MODEL,
            drop_params=True,
            **options,
        ),
        timeout,
    )
    choice = response.choices[0]
    usage = getattr(response, "usage", None)
    log_reply_finished(model, started_at, usage, choice.finish_reason)
    trace_generation(
        model, messages, describe_reply(choice), started_wall, usage, choice.finish_reason
    )
    # A reply cut off by the length limit would be half a JSON text or half a decision.
    if choice.finish_reason not in (*COMPLETE_FINISH_REASONS, "tool_calls"):
        return None
    return choice


# Gemini refuses a schema with size limits or value bounds ("too many states for serving").
# Providers only need the structure; the caller's Pydantic model enforces the limits.
LIMIT_KEYWORDS = frozenset(
    {
        "minLength",
        "maxLength",
        "minItems",
        "maxItems",
        "minimum",
        "maximum",
        "exclusiveMinimum",
        "exclusiveMaximum",
        "pattern",
    }
)
# Keys of these mappings are names chosen by the schema's author, not schema keywords.
NAME_MAPPINGS = ("properties", "$defs")


def strip_limits(node: Any) -> Any:
    """Return a copy of a JSON schema without length, size and value limits."""
    if isinstance(node, list):
        return [strip_limits(item) for item in node]
    if not isinstance(node, dict):
        return node
    return {
        key: (
            {name: strip_limits(sub_schema) for name, sub_schema in value.items()}
            if key in NAME_MAPPINGS
            else strip_limits(value)
        )
        for key, value in node.items()
        if key not in LIMIT_KEYWORDS
    }


def require_all_properties(node: Any) -> Any:
    """Return a copy of a JSON schema in which every object property is required.

    Pydantic leaves fields that have defaults out of "required", and Gemini then simply
    skips them (empty exclusions, no insurer). Pydantic still fills defaults when it
    validates, so this only changes what the provider is asked to write.
    """
    if isinstance(node, list):
        return [require_all_properties(item) for item in node]
    if not isinstance(node, dict):
        return node
    result = {
        key: (
            {name: require_all_properties(sub) for name, sub in value.items()}
            if key in NAME_MAPPINGS
            else require_all_properties(value)
        )
        for key, value in node.items()
    }
    if isinstance(result.get("properties"), dict):
        result["required"] = list(result["properties"])
    return result


def json_response_format(schema: type[BaseModel]) -> dict[str, Any]:
    """Return the provider setting that asks for JSON shaped like `schema`."""
    return {
        "type": "json_schema",
        "json_schema": {
            "name": schema.__name__,
            "schema": require_all_properties(strip_limits(schema.model_json_schema())),
        },
    }


async def complete_json(
    messages: Messages,
    settings: Settings,
    schema: type[BaseModel],
    max_tokens: int = MAX_OUTPUT_TOKENS,
) -> str:
    """Return a model's reply as JSON text shaped like `schema`.

    `max_tokens` must fit the whole JSON: a cut-off reply is unusable.

    The schema is a request, not a promise: models still write wrong values, so the
    caller must validate the text itself.
    """

    async def attempt(model: ModelChoice) -> str | None:
        """Ask one model; None if it returned nothing usable."""
        choice = await request_whole_reply(
            model,
            messages,
            settings.llm_timeout_seconds,
            max_tokens,
            response_format=json_response_format(schema),
        )
        return choice.message.content if choice and choice.message.content else None

    return await first_successful_reply(settings, attempt)


async def complete_with_tools(
    messages: Messages, tools: ToolDefinitions, settings: Settings
) -> AssistantTurn:
    """Let a model answer or ask for tool calls. Our code runs the tools, not the model."""

    async def attempt(model: ModelChoice) -> AssistantTurn | None:
        """Ask one model; None if it returned neither text nor tool calls."""
        # An empty tool list is rejected by some providers; omit it to get a plain answer.
        options = {"tools": tools, "tool_choice": "auto"} if tools else {}
        choice = await request_whole_reply(
            model, messages, settings.llm_timeout_seconds, **options
        )
        if choice is None:
            return None
        calls = [
            ToolCall(call.id, call.function.name, call.function.arguments or "{}")
            for call in choice.message.tool_calls or []
        ]
        content = choice.message.content
        if not calls and not content:
            return None
        return AssistantTurn(content=content, tool_calls=calls, model=model.name)

    return await first_successful_reply(settings, attempt)
