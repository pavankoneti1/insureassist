"""Developer tool: send one question to the language model, without any policy text.

Run:  docker compose exec api python -m app.llm.ask_cli "your question"
"""
import argparse
import asyncio

from app.core.config import get_settings
from app.core.logging import configure_logging
from app.llm import gateway

SYSTEM_PROMPT = "You are a concise insurance assistant."


async def ask(question: str) -> None:
    """Print the reply as it arrives."""
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": question},
    ]
    async for text in gateway.stream_reply(messages, get_settings()):
        print(text, end="", flush=True)
    print()


def main(arguments: list[str] | None = None) -> None:
    """Read the command line and ask."""
    parser = argparse.ArgumentParser(description="Ask the language model.")
    parser.add_argument("question")
    options = parser.parse_args(arguments)
    configure_logging(get_settings().log_level)
    try:
        asyncio.run(ask(options.question))
    except (gateway.LLMUnavailableError, gateway.LLMInterruptedError) as error:
        parser.exit(1, f"\n{error}\n")


if __name__ == "__main__":
    main()
