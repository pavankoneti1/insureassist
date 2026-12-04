"""The golden set: questions with known answers, used to score the chatbot.

Each factual or tricky question names the policy pages that hold its answer, plus a short
`evidence` quote that must really appear on one of those pages. Tests check this against
the PDFs, so a wrong page number in the set cannot go unnoticed.
"""

import json
from enum import StrEnum
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field, model_validator

GOLDEN_SET_PATH = Path(__file__).parent / "golden_set.jsonl"
POLICY_DIRECTORY = Path(__file__).parent.parent / "data" / "sample_policies"


class Category(StrEnum):
    """What a question tests."""

    FACTUAL = "factual"
    TRICKY = "tricky"
    SHOULD_REFUSE = "should_refuse"


class GoldenQuestion(BaseModel):
    """One question and what a correct reply to it contains."""

    model_config = ConfigDict(extra="forbid")

    id: str = Field(min_length=1)
    category: Category
    document: str = Field(min_length=1)
    question: str = Field(min_length=1)
    # What a correct answer says. For a refusal: why the bot must not answer.
    expected_answer: str = Field(min_length=1)
    # PDF pages (counting from 1, as citations do) where the answer is written.
    source_pages: list[int] = Field(default_factory=list)
    # A quote from one of those pages, proving the answer is in the document.
    evidence: str = ""

    @model_validator(mode="after")
    def check_sources_match_category(self) -> "GoldenQuestion":
        """Answerable questions need a source; refusals must not have one."""
        has_source = bool(self.source_pages and self.evidence)
        if self.category is Category.SHOULD_REFUSE:
            if self.source_pages or self.evidence:
                raise ValueError("A should_refuse question has no source pages or evidence.")
        elif not has_source:
            raise ValueError("An answerable question needs source_pages and evidence.")
        return self


def load_golden_set(path: Path = GOLDEN_SET_PATH) -> list[GoldenQuestion]:
    """Read and validate every line of the golden set file."""
    lines = path.read_text(encoding="utf-8").splitlines()
    return [GoldenQuestion.model_validate(json.loads(line)) for line in lines if line.strip()]
