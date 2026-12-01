"""Download the search models, each pinned to one revision.

Run:  uv run python scripts/download_model.py
The Dockerfile runs the same script, so the laptop and the image use identical files.
"""
import sys
from dataclasses import dataclass
from pathlib import Path

from huggingface_hub import snapshot_download

DEFAULT_ROOT = Path("models")
# Only what sentence-transformers needs; the repositories also hold other weight formats.
NEEDED_FILES = ["*.json", "*.txt", "model.safetensors", "1_Pooling/*"]
# Exported variants of the weights, whose settings files would match "*.json".
UNNEEDED_FILES = ["onnx/*", "openvino/*"]


@dataclass(frozen=True)
class Model:
    """One model to fetch, and the folder it is saved in."""

    folder: str
    repository: str
    revision: str


MODELS = (
    # Turns text into vectors.
    Model(
        "bge-small-en-v1.5",
        "BAAI/bge-small-en-v1.5",
        "5c38ec7c405ec4b44b94cc5a9bb96e735b38267a",
    ),
    # Reranks search results.
    Model(
        "ms-marco-MiniLM-L-6-v2",
        "cross-encoder/ms-marco-MiniLM-L-6-v2",
        "233902d25c440f23af6f7d6e94d2946bac0bee0a",
    ),
)


def download_models(root: Path) -> None:
    """Fetch every model into its folder under the root."""
    for model in MODELS:
        snapshot_download(
            model.repository,
            revision=model.revision,
            local_dir=root / model.folder,
            allow_patterns=NEEDED_FILES,
            ignore_patterns=UNNEEDED_FILES,
        )


if __name__ == "__main__":
    download_models(Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_ROOT)
