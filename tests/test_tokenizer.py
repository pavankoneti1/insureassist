"""Tests for the token counter, using a tiny vocabulary built in the test."""
from pathlib import Path

from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace

from app.ingestion.tokenizer import load_token_counter


def test_counter_counts_tokens_from_the_vocabulary_file(tmp_path: Path) -> None:
    """The file is loaded once and used for counting."""
    tiny = Tokenizer(WordLevel({"[UNK]": 0, "waiting": 1, "period": 2}, unk_token="[UNK]"))
    tiny.pre_tokenizer = Whitespace()
    path = tmp_path / "tokenizer.json"
    tiny.save(str(path))

    count_tokens = load_token_counter(path)

    assert count_tokens("waiting period applies") == 3
    assert count_tokens("") == 0
    assert load_token_counter(path) is count_tokens
