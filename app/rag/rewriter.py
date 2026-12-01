"""Turn a follow-up such as "Can it be reduced?" into a question that can be searched."""
import logging

from app.core.config import Settings
from app.llm import gateway
from app.rag import prompts, retriever
from app.rag.history import Turn

logger = logging.getLogger(__name__)


async def rewrite_question(question: str, turns: list[Turn], settings: Settings) -> str:
    """Return a standalone version of the question, or the original if that is not possible."""
    if not turns:
        return question
    messages = prompts.build_rewrite_messages(question, turns)
    try:
        reply = "".join([text async for text in gateway.stream_reply(messages, settings)])
    except (gateway.LLMUnavailableError, gateway.LLMInterruptedError) as error:
        logger.warning("question not rewritten", extra={"error": type(error).__name__})
        return question
    lines = reply.strip().splitlines()
    rewritten = lines[0].strip().strip('"') if lines else ""
    # An empty or oversized reply is not a usable question.
    if not rewritten or len(rewritten) > retriever.MAX_QUESTION_CHARACTERS:
        logger.warning("question not rewritten", extra={"error": "UnusableReply"})
        return question
    return rewritten
