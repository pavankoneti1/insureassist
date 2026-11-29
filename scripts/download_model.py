"""Download the embedding model, pinned to one revision.

Run:  uv run python scripts/download_model.py
The Dockerfile runs the same script, so the laptop and the image use identical files.
"""
import sys
from pathlib import Path

from huggingface_hub import snapshot_download

MODEL_ID = "BAAI/bge-small-en-v1.5"
MODEL_REVISION = "5c38ec7c405ec4b44b94cc5a9bb96e735b38267a"
DEFAULT_TARGET = Path("models/bge-small-en-v1.5")
# Only what sentence-transformers needs; the repository also holds other weight formats.
NEEDED_FILES = ["*.json", "*.txt", "model.safetensors", "1_Pooling/*"]


def download_model(target: Path) -> None:
    """Fetch the model files into the target folder."""
    snapshot_download(
        MODEL_ID, revision=MODEL_REVISION, local_dir=target, allow_patterns=NEEDED_FILES
    )


if __name__ == "__main__":
    download_model(Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_TARGET)
