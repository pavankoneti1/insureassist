"""Turn text into vectors with bge-small, running on the CPU."""
from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING

from app.db.models import EMBEDDING_DIMENSIONS

if TYPE_CHECKING:
    from sentence_transformers import SentenceTransformer

BATCH_SIZE = 32
# bge models expect this prefix on search questions, but not on the stored passages.
QUERY_INSTRUCTION = "Represent this sentence for searching relevant passages: "
# With the 400-token chunk, a short heading still fits within the model's 512 tokens.
MAX_HEADING_CHARACTERS = 200


@lru_cache
def load_model(model_dir: Path) -> "SentenceTransformer":
    """Load the model from disk once per process. Nothing is downloaded."""
    # Imported here because it takes seconds, and the API process does not need it yet.
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(str(model_dir), device="cpu", local_files_only=True)


def passage_text(heading: str | None, content: str) -> str:
    """Put the heading in front of the chunk, so the vector also reflects its section."""
    if not heading:
        return content
    return f"{heading[:MAX_HEADING_CHARACTERS]}\n{content}"


def embed_passages(texts: list[str], model_dir: Path) -> list[list[float]]:
    """Return one normalised vector per text, computed in batches."""
    if not texts:
        return []
    vectors = load_model(model_dir).encode(
        texts, batch_size=BATCH_SIZE, normalize_embeddings=True, show_progress_bar=False
    )
    if vectors.shape[1] != EMBEDDING_DIMENSIONS:
        raise ValueError(
            f"The model gives {vectors.shape[1]} numbers; "
            f"the database expects {EMBEDDING_DIMENSIONS}."
        )
    return vectors.tolist()


def embed_query(question: str, model_dir: Path) -> list[float]:
    """Return the vector used to search for passages that answer the question."""
    return embed_passages([QUERY_INSTRUCTION + question], model_dir)[0]
