"""Tests for the agent's tools. The database and the search are faked."""
import asyncio
import json
import logging
import uuid
from unittest.mock import AsyncMock, MagicMock

import pytest

from app.agent import tools
from app.core.config import Settings
from app.db.models import ExtractionStatus, Policy
from app.llm import gateway
from app.rag.retriever import RetrievedChunk

DOCUMENT_ID = uuid.uuid4()
SETTINGS = Settings(_env_file=None)
WAITING = [
    {"condition": "Pre-existing diseases", "months": 36, "page": 5},
    {"condition": "Cataract", "months": 24, "page": 6},
    {"condition": "Maternity", "months": 48, "page": 7},
]
EXCLUSIONS = [
    {"code": "Excl 18", "title": "Cosmetic surgery", "description": "Not covered.", "page": 9},
    {"code": None, "title": "War", "description": "", "page": 10},
    {"code": "Excl 4", "title": "Dental treatment", "description": "Except accidents.", "page": 9},
]


def make_policy(status: ExtractionStatus = ExtractionStatus.DONE, **changes: object) -> Policy:
    """A summary row as loaded from the database."""
    values = {
        "extraction_status": status,
        "insurer": "ACME",
        "policy_number": "P/1",
        "sum_insured": "Rs. 5,00,000",
        "waiting_periods": WAITING,
        "exclusions": EXCLUSIONS,
    }
    return Policy(**(values | changes))


def make_tools(policy: Policy | None = None) -> tools.PolicyTools:
    """Tools over a fake database that holds the given summary."""
    database = MagicMock()
    database.scalar = AsyncMock(return_value=policy)
    database.commit = AsyncMock()
    return tools.PolicyTools(database, DOCUMENT_ID, SETTINGS)


def call(agent_tools: tools.PolicyTools, name: str, arguments: object = None) -> dict:
    """Run a tool the way the loop does: JSON text in, JSON text out."""
    raw = arguments if isinstance(arguments, str) else json.dumps(arguments or {})
    return json.loads(asyncio.run(agent_tools.run(name, raw)).content)


def chunk(index: int, pages: tuple[int, int] = (3, 3), content: str = "clause") -> RetrievedChunk:
    """A search result."""
    return RetrievedChunk(DOCUMENT_ID, "p.pdf", index, pages[0], pages[1], "HEADING", content, 1.0)


def fake_search(monkeypatch: pytest.MonkeyPatch, *results: RetrievedChunk) -> AsyncMock:
    """Make the policy search return the given chunks."""
    search = AsyncMock(return_value=list(results))
    monkeypatch.setattr(tools.retriever, "retrieve", search)
    return search


# --- what the model is told ---


def test_the_model_is_offered_exactly_the_four_tools() -> None:
    """Names match the plan, and the tools take no policy ID."""
    names = [definition["function"]["name"] for definition in tools.TOOL_DEFINITIONS]

    assert names == [
        "search_policy",
        "get_policy_summary",
        "check_waiting_period",
        "list_exclusions",
    ]
    for definition in tools.TOOL_DEFINITIONS:
        assert "policy_id" not in str(definition)
        assert "document_id" not in str(definition)


def test_definitions_and_argument_checks_agree() -> None:
    """What the model is told to send is what the code accepts."""
    models = {
        "search_policy": tools.SearchArguments,
        "get_policy_summary": tools.NoArguments,
        "check_waiting_period": tools.WaitingPeriodArguments,
        "list_exclusions": tools.ExclusionArguments,
    }
    for definition in tools.TOOL_DEFINITIONS:
        function = definition["function"]
        parameters = function["parameters"]
        model_fields = models[function["name"]].model_fields
        assert set(parameters["properties"]) == set(model_fields)
        required = {name for name, field in model_fields.items() if field.is_required()}
        assert set(parameters.get("required", [])) == required


def test_definitions_survive_the_provider_schema_filter() -> None:
    """Gemini refuses schemas with limits, so none may be written into the definitions."""
    assert gateway.strip_limits(tools.TOOL_DEFINITIONS) == tools.TOOL_DEFINITIONS


# --- bad requests become messages to the model, never crashes ---


@pytest.mark.parametrize(
    ("name", "arguments", "expected"),
    [
        ("delete_everything", {}, "Unknown tool. Available tools: search_policy"),
        ("search_policy", "not json", "Invalid arguments"),
        ("search_policy", {}, "query: Field required"),
        ("search_policy", {"query": ""}, "query"),
        ("search_policy", {"query": "x", "document_id": "other"}, "document_id"),
        ("check_waiting_period", {"condition": "x", "months_since_start": -1}, "months_since"),
        ("check_waiting_period", {"condition": "x", "months_since_start": "a"}, "months_since"),
        ("list_exclusions", {"keyword": "x" * 201}, "keyword"),
        ("get_policy_summary", {"anything": 1}, "anything"),
    ],
)
def test_wrong_requests_get_an_explanation(name: str, arguments: object, expected: str) -> None:
    """The model can read the reason and ask again."""
    result = call(make_tools(make_policy()), name, arguments)

    assert expected in result["error"]


def test_a_tool_that_crashes_returns_a_generic_message(caplog: pytest.LogCaptureFixture) -> None:
    """Internal errors are logged for us and hidden from the model."""
    agent_tools = make_tools(make_policy())
    agent_tools.database.scalar = AsyncMock(side_effect=OSError("secret connection string"))

    result = call(agent_tools, "get_policy_summary")

    assert result == {"error": tools.FAILED_TOOL_MESSAGE}
    assert any(record.levelno == logging.ERROR for record in caplog.records)


def test_tool_logs_hold_names_and_sizes_but_not_text(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """Questions and policy text stay out of the logs."""
    caplog.set_level(logging.INFO, logger="app.agent.tools")
    fake_search(monkeypatch, chunk(1, content="secret policy words"))

    call(make_tools(), "search_policy", {"query": "secret question"})

    record = caplog.records[-1]
    assert (record.tool, record.ok) == ("search_policy", True)
    assert record.result_characters > 0
    logged = " ".join(str(vars(item)) for item in caplog.records)
    assert "secret" not in logged


# --- search_policy ---


def test_search_returns_numbered_clauses_with_pages(monkeypatch: pytest.MonkeyPatch) -> None:
    """The model gets IDs to cite, and every clause it saw is remembered."""
    search = fake_search(monkeypatch, chunk(4, (3, 4)), chunk(9, content="other"))
    agent_tools = make_tools()

    result = call(agent_tools, "search_policy", {"query": "cataract cover"})

    assert [item["id"] for item in result["results"]] == ["chunk-4", "chunk-9"]
    assert result["results"][0]["pages"] == "3-4"
    assert result["results"][0]["heading"] == "HEADING"
    assert set(agent_tools.shown) == {"chunk-4", "chunk-9"}
    assert agent_tools.shown["chunk-4"].page_end == 4
    # Always this agent's own document, and a bounded number of results.
    assert search.await_args.args[1] == DOCUMENT_ID
    assert search.await_args.args[4] == tools.SEARCH_RESULTS


def test_search_with_no_matches_says_so(monkeypatch: pytest.MonkeyPatch) -> None:
    """An empty answer is explained, so the model does not wait for more."""
    fake_search(monkeypatch)
    agent_tools = make_tools()

    result = call(agent_tools, "search_policy", {"query": "unicorns"})

    assert result["results"] == []
    assert "Try different words" in result["note"]
    assert agent_tools.shown == {}


def test_search_releases_the_database_connection(monkeypatch: pytest.MonkeyPatch) -> None:
    """The model may take many seconds before its next step."""
    fake_search(monkeypatch, chunk(1))
    agent_tools = make_tools()

    call(agent_tools, "search_policy", {"query": "x"})

    agent_tools.database.commit.assert_awaited()


def test_a_search_the_retriever_rejects_is_explained(monkeypatch: pytest.MonkeyPatch) -> None:
    """A query the retriever refuses becomes a message, not a crash."""
    refusal = ValueError("The question must have 1 to 1000 characters.")
    monkeypatch.setattr(tools.retriever, "retrieve", AsyncMock(side_effect=refusal))

    result = call(make_tools(), "search_policy", {"query": "x"})

    assert "1000 characters" in result["error"]


def test_very_long_clauses_are_shortened(monkeypatch: pytest.MonkeyPatch) -> None:
    """One clause cannot use up the model's token budget."""
    fake_search(monkeypatch, chunk(1, content="word " * 2000))

    result = call(make_tools(), "search_policy", {"query": "x"})

    text = result["results"][0]["text"]
    assert len(text) <= tools.MAX_TEXT_CHARACTERS + len(" [shortened]")
    assert text.endswith("[shortened]")


# --- get_policy_summary ---


def test_summary_gives_headline_facts_and_counts() -> None:
    """The long lists come from their own tools."""
    result = call(make_tools(make_policy()), "get_policy_summary")

    assert result == {
        "insurer": "ACME",
        "policy_number": "P/1",
        "sum_insured": "Rs. 5,00,000",
        "waiting_periods_listed": 3,
        "exclusions_listed": 3,
    }


@pytest.mark.parametrize(
    "policy",
    [None, make_policy(ExtractionStatus.PENDING), make_policy(ExtractionStatus.WAITING)],
    ids=["no row", "pending", "waiting"],
)
def test_unfinished_summary_points_the_model_at_the_text(policy: Policy | None) -> None:
    """The agent still works: it falls back to searching the policy."""
    for name, arguments in (
        ("get_policy_summary", {}),
        ("check_waiting_period", {"condition": "x", "months_since_start": 1}),
        ("list_exclusions", {}),
    ):
        result = call(make_tools(policy), name, arguments)

        assert result["error"] == tools.NOT_READY_NOTE


def test_the_summary_row_is_read_once_per_claim() -> None:
    """Three tool calls, one query."""
    agent_tools = make_tools(make_policy())

    call(agent_tools, "get_policy_summary")
    call(agent_tools, "list_exclusions")
    call(agent_tools, "check_waiting_period", {"condition": "cataract", "months_since_start": 1})

    agent_tools.database.scalar.assert_awaited_once()


# --- check_waiting_period ---


@pytest.mark.parametrize(
    ("months", "passed", "remaining"),
    [(0, False, 24), (23, False, 1), (24, True, 0), (60, True, 0)],
)
def test_waiting_period_sum_is_done_by_the_tool(months: int, passed: bool, remaining: int) -> None:
    """Exactly on the last month counts as passed; the model never does the sum."""
    result = call(
        make_tools(make_policy()),
        "check_waiting_period",
        {"condition": "cataract surgery", "months_since_start": months},
    )

    match = result["matches"][0]
    assert match["condition"] == "Cataract"
    assert match["required_months"] == 24
    assert match["waiting_period_passed"] is passed
    assert match["months_remaining"] == remaining
    assert match["page"] == 6


def test_a_condition_is_matched_by_shared_words() -> None:
    """"existing disease" finds "Pre-existing diseases"."""
    result = call(
        make_tools(make_policy()),
        "check_waiting_period",
        {"condition": "existing disease", "months_since_start": 12},
    )

    assert [m["condition"] for m in result["matches"]] == ["Pre-existing diseases"]


def test_an_unlisted_condition_is_not_guessed() -> None:
    """No match means "look in the text", never a made-up answer."""
    result = call(
        make_tools(make_policy()),
        "check_waiting_period",
        {"condition": "dengue", "months_since_start": 12},
    )

    assert result["matches"] == []
    assert "search_policy" in result["note"]


def test_short_words_do_not_cause_false_matches() -> None:
    """"of the" would otherwise match everything."""
    assert tools.find_waiting_periods(WAITING, "of the in") == []


def test_matched_waiting_periods_become_citable() -> None:
    """The answer may cite a waiting period the tool showed."""
    agent_tools = make_tools(make_policy())

    call(agent_tools, "check_waiting_period", {"condition": "cataract", "months_since_start": 1})

    clause = agent_tools.shown["waiting-1"]
    assert (clause.page_start, clause.text) == (6, "Cataract: 24 months.")


def test_waiting_matches_are_limited() -> None:
    """A very broad word cannot flood the model."""
    many = [{"condition": f"Illness {n}", "months": 1, "page": 1} for n in range(20)]

    assert len(tools.find_waiting_periods(many, "illness")) == tools.MAX_WAITING_MATCHES


# --- list_exclusions ---


def test_all_exclusions_are_listed_with_ids_and_pages() -> None:
    """IDs follow the stored order, so they are stable."""
    agent_tools = make_tools(make_policy())

    result = call(agent_tools, "list_exclusions")

    assert [item["id"] for item in result["exclusions"]] == [
        "exclusion-0",
        "exclusion-1",
        "exclusion-2",
    ]
    assert result["exclusions"][0] == {
        "id": "exclusion-0",
        "page": 9,
        "text": "Excl 18: Cosmetic surgery. Not covered.",
    }
    assert result["exclusions"][1]["text"] == "War."
    assert set(agent_tools.shown) == {"exclusion-0", "exclusion-1", "exclusion-2"}


def test_a_keyword_narrows_the_exclusions_and_keeps_their_ids() -> None:
    """Case is ignored, codes are searched too, and IDs still point at the stored entry."""
    by_word = call(make_tools(make_policy()), "list_exclusions", {"keyword": "DENTAL"})
    by_code = call(make_tools(make_policy()), "list_exclusions", {"keyword": "excl 18"})

    assert [item["id"] for item in by_word["exclusions"]] == ["exclusion-2"]
    assert [item["id"] for item in by_code["exclusions"]] == ["exclusion-0"]


def test_only_the_listed_exclusions_become_citable() -> None:
    """A clause the model never saw cannot be cited."""
    agent_tools = make_tools(make_policy())

    call(agent_tools, "list_exclusions", {"keyword": "war"})

    assert set(agent_tools.shown) == {"exclusion-1"}


def test_no_matching_exclusion_is_explained() -> None:
    """An empty list comes with a reason."""
    result = call(make_tools(make_policy()), "list_exclusions", {"keyword": "zzz"})

    assert result == {"exclusions": [], "note": "No exclusion matched."}


def test_a_long_exclusion_list_is_cut_and_the_model_is_told() -> None:
    """The note tells the model to narrow the list instead of assuming it saw everything."""
    many = [{"code": None, "title": f"Item {n}", "description": "", "page": 1} for n in range(45)]

    result = call(make_tools(make_policy(exclusions=many)), "list_exclusions")

    assert len(result["exclusions"]) == tools.MAX_EXCLUSIONS_RETURNED
    assert "45 exclusions match" in result["note"]
    assert "keyword" in result["note"]


def test_a_result_says_whether_the_tool_worked() -> None:
    """The loop records success or failure without reading the JSON."""
    agent_tools = make_tools(make_policy())

    worked = asyncio.run(agent_tools.run("get_policy_summary", "{}"))
    failed = asyncio.run(agent_tools.run("nope", "{}"))

    assert (worked.ok, failed.ok) == (True, False)


@pytest.mark.parametrize(
    ("asked", "stored"),
    [
        ("cataract", "Cataracts"),
        ("Cataracts", "cataract surgery"),
        ("hernia", "Hernia of all types"),
    ],
)
def test_plural_and_singular_conditions_match(asked: str, stored: str) -> None:
    """Regression: "cataract" did not find "Cataracts", so a passed wait looked unknown."""
    periods = [{"condition": stored, "months": 24, "page": 8}]

    assert len(tools.find_waiting_periods(periods, asked)) == 1


def test_singular_keeps_words_that_only_end_in_s() -> None:
    """Words ending in "ss", and short words, stay as they are."""
    assert tools.singular("cataracts") == "cataract"
    assert tools.singular("class") == "class"
    assert tools.singular("gas") == "gas"
