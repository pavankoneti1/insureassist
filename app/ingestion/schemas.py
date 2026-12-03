"""The shape of the facts pulled out of a policy. The model fills it; Pydantic checks it."""

from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, StringConstraints

# Model output is untrusted text that will be stored and shown, so every field has a cap.
SHORT_TEXT_LIMIT = 200
LONG_TEXT_LIMIT = 1000
MAX_WAITING_PERIODS = 50
MAX_EXCLUSIONS = 100
# The longest waiting period in practice is 4 years; this only rejects absurd values.
MAX_WAITING_MONTHS = 120

ShortText = Annotated[str, StringConstraints(strip_whitespace=True, max_length=SHORT_TEXT_LIMIT)]
LongText = Annotated[str, StringConstraints(strip_whitespace=True, max_length=LONG_TEXT_LIMIT)]
# Pages count from 1, like the citations shown to the user.
PageNumber = Annotated[int, Field(ge=1)]


class WaitingPeriod(BaseModel):
    """A condition that is covered only after the policy has run for some months."""

    # Extra keys from the model are an error, so a misspelt field is caught and retried.
    model_config = ConfigDict(extra="forbid")

    condition: ShortText = Field(min_length=1)
    months: Annotated[int, Field(ge=0, le=MAX_WAITING_MONTHS)]
    page: PageNumber


class Exclusion(BaseModel):
    """Something the policy does not pay for."""

    model_config = ConfigDict(extra="forbid")

    # Many policies number their exclusions, such as "Excl 18"; others have no code.
    code: ShortText | None = None
    title: ShortText = Field(min_length=1)
    description: LongText = ""
    page: PageNumber


class PolicySummary(BaseModel):
    """The key facts of one policy. A fact the document does not state stays empty."""

    model_config = ConfigDict(extra="forbid")

    policy_number: ShortText | None = None
    insurer: ShortText | None = None
    # Kept as written ("Rs. 5,00,000", "Plan A to D"): plans often offer several amounts.
    sum_insured: ShortText | None = None
    waiting_periods: list[WaitingPeriod] = Field(
        default_factory=list, max_length=MAX_WAITING_PERIODS
    )
    exclusions: list[Exclusion] = Field(default_factory=list, max_length=MAX_EXCLUSIONS)
