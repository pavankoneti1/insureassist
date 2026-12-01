"""Reorder search candidates with a cross-encoder, which reads question and passage together."""
from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from sentence_transformers import CrossEncoder

# Question plus passage; longer input is cut off by the model.
MAX_TOKENS = 512
BATCH_SIZE = 16


@lru_cache
def load_model(model_dir: Path) -> "CrossEncoder":
    """Load the model from disk once per process. Nothing is downloaded."""
    # Imported here because it takes seconds, and only searching needs it.
    from sentence_transformers import CrossEncoder

    return CrossEncoder(
        str(model_dir), device="cpu", max_length=MAX_TOKENS, local_files_only=True
    )


def score_passages(question: str, passages: list[str], model_dir: Path) -> list[float]:
    """Return one relevance score per passage. Higher is more relevant; there is no fixed range."""
    if not passages:
        return []
    pairs = [(question, passage) for passage in passages]
    scores = load_model(model_dir).predict(pairs, batch_size=BATCH_SIZE, show_progress_bar=False)
    return [float(score) for score in scores]
