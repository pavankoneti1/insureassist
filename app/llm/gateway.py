"""The only place that calls a language model: streaming, timeouts, retries and fallback."""
import asyncio
import logging
import time
from collections.abc import AsyncIterator
from dataclasses import dataclass

import litellm

from app.core.config import Settings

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

Messages = list[dict[str, str]]


class LLMUnavailableError(RuntimeError):
    """No model produced any text."""


class LLMInterruptedError(RuntimeError):
    """The reply stopped part way. The text received so far is incomplete."""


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
            yield text

    # Only counts and timings are logged, never the question or the answer.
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
    if finish_reason not in COMPLETE_FINISH_REASONS:
        raise LLMInterruptedError(f"The reply was cut off ({finish_reason}).")


async def stream_reply(messages: Messages, settings: Settings) -> AsyncIterator[str]:
    """Stream a reply, switching to the fallback model if the first one gives nothing.

    Once any text has been sent there is no switching: a second model would write a
    different answer. Raises LLMUnavailableError or LLMInterruptedError.
    """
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
        else:
            if has_text:
                return
            logger.warning("llm reply was empty", extra={"model": model.name})
    raise LLMUnavailableError("No language model could answer. Please try again shortly.")
