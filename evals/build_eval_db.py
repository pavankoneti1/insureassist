"""Build the experiment database with a chosen chunk size.

Usage:  python -m evals.build_eval_db --chunk-tokens 800
Then:   python -m evals.run_evals --eval-db --chunk-tokens 800 --label chunk-800
"""

import argparse

from app.ingestion import chunker
from evals import eval_database


def main() -> None:
    """Parse the chunk size, build the database and print what was stored."""
    parser = argparse.ArgumentParser(description="Fill the experiment database.")
    parser.add_argument("--chunk-tokens", type=int, default=chunker.MAX_TOKENS)
    arguments = parser.parse_args()
    counts = eval_database.build(arguments.chunk_tokens)
    for filename, chunk_count in counts.items():
        print(f"{chunk_count:4d} chunks  {filename}")


if __name__ == "__main__":
    main()
