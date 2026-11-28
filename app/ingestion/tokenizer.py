"""Count tokens exactly as the embedding model will."""
from collections.abc import Callable
from functools import lru_cache
from pathlib import Path

from tokenizers import Tokenizer

TokenCounter = Callable[[str], int]


@lru_cache
def load_token_counter(tokenizer_path: Path) -> TokenCounter:
    """Load the vocabulary file once and return a function that counts tokens.

    The count excludes the two special tokens the model adds, which the chunk size
    limit leaves room for.
    """
    tokenizer = Tokenizer.from_file(str(tokenizer_path))

    def count_tokens(text: str) -> int:
        """Return how many tokens the text has."""
        return len(tokenizer.encode(text, add_special_tokens=False).ids)

    return count_tokens
