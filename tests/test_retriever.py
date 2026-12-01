"""Tests for search, merging, reranking and the search command. Database and models are faked."""
import asyncio
import sys
import uuid
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import numpy
import pytest
from sqlalchemy.dialects import postgresql

from app.core.config import Settings
from app.db import session
from app.rag import embeddings, reranker, retriever, search_cli

DOCUMENT_ID = uuid.uuid4()
VECTOR = [0.1] * embeddings.EMBEDDING_DIMENSIONS


def fake_database(rows: list[SimpleNamespace]) -> AsyncMock:
    """A session whose queries return the given rows."""
    database = AsyncMock()
    result = MagicMock()
    result.all.return_value = rows
    database.execute.return_value = result
    return database


def row(index: int, distance: float) -> SimpleNamespace:
    """One database row."""
    return SimpleNamespace(
        document_id=DOCUMENT_ID,
        filename="policy.pdf",
        chunk_index=index,
        page_number=7,
        page_end=8,
        section_heading="SECTION D",
        content=f"clause   {index}\ntext",
        distance=distance,
    )


def result(score: float = 0.8, heading: str | None = "SECTION D") -> retriever.RetrievedChunk:
    """One search result."""
    return retriever.RetrievedChunk(
        DOCUMENT_ID, "policy.pdf", 25, 7, 8, heading, "a  b\nc " * 200, score
    )


def test_query_gets_the_search_instruction(monkeypatch: pytest.MonkeyPatch) -> None:
    """Only questions carry the bge prefix."""
    embed = MagicMock(return_value=[VECTOR])
    monkeypatch.setattr(embeddings, "embed_passages", embed)

    assert embeddings.embed_query("Is it covered?", Path("m")) == VECTOR
    assert embed.call_args.args[0] == [embeddings.QUERY_INSTRUCTION + "Is it covered?"]


def test_search_filters_orders_and_limits() -> None:
    """One document, ready only, nearest first, without loading vectors."""
    database = fake_database([])

    asyncio.run(retriever.search_by_vector(database, DOCUMENT_ID, VECTOR, 5))

    setting, query = (call.args[0] for call in database.execute.await_args_list)
    assert "hnsw.iterative_scan" in str(setting)
    compiled = query.compile(dialect=postgresql.dialect())
    sql = str(compiled)
    selected = sql.split("FROM")[0]
    assert "<=>" in sql
    assert "chunks.document_id = " in sql
    assert "documents.status = " in sql
    assert "ORDER BY distance" in sql
    assert "LIMIT" in sql
    assert "chunks.embedding," not in selected
    assert DOCUMENT_ID in compiled.params.values()


def test_rows_become_scored_results_in_order() -> None:
    """Distance turns into similarity, and citation details are kept."""
    database = fake_database([row(25, 0.2), row(26, 0.3)])

    results = asyncio.run(retriever.search_by_vector(database, DOCUMENT_ID, VECTOR, 2))

    assert [r.chunk_index for r in results] == [25, 26]
    assert results[0].score == pytest.approx(0.8)
    assert (results[0].page_start, results[0].page_end, results[0].filename) == (7, 8, "policy.pdf")


def candidate(index: int, score: float = 0.5) -> retriever.RetrievedChunk:
    """A search result with its own position in the document."""
    return retriever.RetrievedChunk(
        DOCUMENT_ID, "policy.pdf", index, 1, 1, "H", f"text {index}", score
    )


def indexes(results: list[retriever.RetrievedChunk]) -> list[int]:
    """The chunk numbers in order."""
    return [chunk.chunk_index for chunk in results]


def make_settings(**changes: object) -> Settings:
    """Settings that ignore the real .env."""
    return Settings(_env_file=None, **changes)


def test_retrieve_searches_both_ways_then_reranks(monkeypatch: pytest.MonkeyPatch) -> None:
    """The trimmed question drives both searches, and the merged list is reranked."""
    embed = MagicMock(return_value=VECTOR)
    by_meaning = AsyncMock(return_value=[candidate(1), candidate(2)])
    by_words = AsyncMock(return_value=[candidate(3), candidate(2)])
    rerank = AsyncMock(return_value=[candidate(3)])
    monkeypatch.setattr(embeddings, "embed_query", embed)
    monkeypatch.setattr(retriever, "search_by_vector", by_meaning)
    monkeypatch.setattr(retriever, "search_by_keywords", by_words)
    monkeypatch.setattr(retriever, "rerank", rerank)
    settings = make_settings()

    results = asyncio.run(
        retriever.retrieve(AsyncMock(), DOCUMENT_ID, "  waiting period?  ", settings)
    )

    assert indexes(results) == [3]
    embed.assert_called_once_with("waiting period?", settings.embedding_model_dir)
    assert by_meaning.await_args.args[1:] == (DOCUMENT_ID, VECTOR, retriever.CANDIDATES)
    assert by_words.await_args.args[1:] == (
        DOCUMENT_ID,
        "waiting period?",
        retriever.CANDIDATES,
    )
    question, merged, top_k, _ = rerank.await_args.args
    assert (question, top_k) == ("waiting period?", retriever.DEFAULT_TOP_K)
    assert indexes(merged) == [2, 1, 3]


def test_keyword_search_matches_any_word_within_one_ready_document() -> None:
    """Words are combined with "or", ranked and limited."""
    database = fake_database(
        [SimpleNamespace(**(vars(row(25, 0)) | {"rank": 0.4}))]
    )

    results = asyncio.run(
        retriever.search_by_keywords(database, DOCUMENT_ID, "What is Excl 01?", 20)
    )

    assert (indexes(results), results[0].score) == ([25], 0.4)
    compiled = database.execute.await_args.args[0].compile(dialect=postgresql.dialect())
    sql, values = str(compiled), list(compiled.params.values())
    assert "plainto_tsquery" in sql
    assert "ts_rank_cd(chunks.search_vector" in sql
    assert "chunks.search_vector @@" in sql
    assert "chunks.document_id = " in sql
    assert "documents.status = " in sql
    assert "ORDER BY rank DESC, chunks.chunk_index" in sql
    assert "What is Excl01?" in values
    assert {"&", "|", 20} <= set(values)
    # The question travels as a bound parameter, never as SQL text.
    assert "Excl" not in sql


def test_chunks_found_by_both_searches_rank_highest() -> None:
    """Points add up across lists."""
    first = [candidate(10), candidate(11), candidate(12), candidate(13)]
    second = [candidate(20), candidate(21), candidate(13)]

    merged = retriever.fuse_rankings([first, second], limit=10)

    assert merged[0].chunk_index == 13
    assert merged[0].score == pytest.approx(1 / 64 + 1 / 63)
    assert indexes(merged)[1:3] == [10, 20]
    assert len(indexes(merged)) == len(set(indexes(merged))) == 6


def test_a_small_constant_favours_a_single_first_place() -> None:
    """k controls how much top positions dominate."""
    first = [candidate(1), candidate(8), candidate(9), candidate(2)]
    second = [candidate(7), candidate(6), candidate(2)]

    assert retriever.fuse_rankings([first, second], 1, k=60)[0].chunk_index == 2
    assert retriever.fuse_rankings([first, second], 1, k=1)[0].chunk_index == 1


def test_fusion_limits_results_and_handles_empty_lists() -> None:
    """Either search may find nothing."""
    assert retriever.fuse_rankings([[], []], 5) == []
    assert indexes(retriever.fuse_rankings([[candidate(1), candidate(2)], []], 1)) == [1]


def test_reranker_scores_decide_the_final_order(monkeypatch: pytest.MonkeyPatch) -> None:
    """Passages include headings, and the best scores win."""
    score = MagicMock(return_value=[-2.0, 5.0, 1.0])
    monkeypatch.setattr(reranker, "score_passages", score)
    settings = make_settings()
    candidates = [candidate(1), candidate(2), candidate(3)]

    results = asyncio.run(retriever.rerank("q", candidates, 2, settings))

    assert indexes(results) == [2, 3]
    assert results[0].score == 5.0
    question, passages, model_dir = score.call_args.args
    assert (question, passages[0], model_dir) == ("q", "H\ntext 1", settings.reranker_model_dir)


@pytest.mark.parametrize("enabled", [True, False], ids=["model fails", "switched off"])
def test_merged_order_is_kept_without_the_reranker(
    monkeypatch: pytest.MonkeyPatch, enabled: bool
) -> None:
    """Search still answers."""
    score = MagicMock(side_effect=OSError("model missing"))
    monkeypatch.setattr(reranker, "score_passages", score)
    candidates = [candidate(1), candidate(2), candidate(3)]

    results = asyncio.run(
        retriever.rerank("q", candidates, 2, make_settings(rerank_enabled=enabled))
    )

    assert indexes(results) == [1, 2]
    assert score.called is enabled


@pytest.mark.parametrize(("value", "enabled"), [("", True), ("false", False), ("true", True)])
def test_reranker_switch_reads_the_environment(
    monkeypatch: pytest.MonkeyPatch, value: str, enabled: bool
) -> None:
    """Compose passes an empty string when the variable is unset, which keeps the default."""
    monkeypatch.setenv("RERANK_ENABLED", value)

    assert make_settings().rerank_enabled is enabled


def test_reranker_loads_once_from_disk_on_the_cpu(monkeypatch: pytest.MonkeyPatch) -> None:
    """No network access."""
    library = ModuleType("sentence_transformers")
    library.CrossEncoder = MagicMock()
    monkeypatch.setitem(sys.modules, "sentence_transformers", library)
    reranker.load_model.cache_clear()

    assert reranker.load_model(Path("m")) is reranker.load_model(Path("m"))

    library.CrossEncoder.assert_called_once_with(
        "m", device="cpu", max_length=reranker.MAX_TOKENS, local_files_only=True
    )
    reranker.load_model.cache_clear()


def test_reranker_returns_one_plain_score_per_passage(monkeypatch: pytest.MonkeyPatch) -> None:
    """Pairs of question and passage are scored; no passages means no model."""
    model = MagicMock()
    model.predict.return_value = numpy.array([0.5, -1.0], dtype=numpy.float32)
    monkeypatch.setattr(reranker, "load_model", lambda _dir: model)

    scores = reranker.score_passages("q", ["a", "b"], Path("m"))

    assert scores == [0.5, -1.0]
    assert all(type(value) is float for value in scores)
    assert model.predict.call_args.args[0] == [("q", "a"), ("q", "b")]
    assert reranker.score_passages("q", [], Path("m")) == []
    model.predict.assert_called_once()


@pytest.mark.parametrize(
    ("question", "top_k"),
    [("   ", 5), ("x" * 1001, 5), ("fine", 0), ("fine", retriever.MAX_TOP_K + 1)],
)
def test_invalid_requests_are_rejected_before_any_work(
    monkeypatch: pytest.MonkeyPatch, question: str, top_k: int
) -> None:
    """No embedding or query runs for bad input."""
    embed = MagicMock()
    monkeypatch.setattr(embeddings, "embed_query", embed)
    database = AsyncMock()

    with pytest.raises(ValueError):
        asyncio.run(
            retriever.retrieve(database, DOCUMENT_ID, question, make_settings(), top_k)
        )

    embed.assert_not_called()
    database.execute.assert_not_awaited()


def test_the_only_ready_document_is_chosen() -> None:
    """No name is needed when there is one candidate."""
    database = fake_database([SimpleNamespace(id=DOCUMENT_ID, filename="a.pdf")])

    assert asyncio.run(search_cli.find_document(database, None)) == DOCUMENT_ID


@pytest.mark.parametrize(
    ("names", "message"), [([], "No ready document"), (["a.pdf", "b.pdf"], "a.pdf, b.pdf")]
)
def test_missing_or_ambiguous_document_is_explained(names: list[str], message: str) -> None:
    """The user is told what to do."""
    database = fake_database([SimpleNamespace(id=uuid.uuid4(), filename=n) for n in names])

    with pytest.raises(LookupError, match=message):
        asyncio.run(search_cli.find_document(database, None))


def test_result_is_shown_with_pages_and_a_short_preview() -> None:
    """Whitespace is tidied and the preview is limited."""
    shown = search_cli.format_result(1, result(heading=None))

    assert shown.startswith("1. chunk 25 | pages 7-8 | score 0.800")
    assert "(no heading)" in shown
    assert len(shown.splitlines()[-1].strip()) <= search_cli.PREVIEW_CHARACTERS


def test_search_command_prints_results_and_closes(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The command connects, searches, prints and disconnects."""
    close_engine = AsyncMock()
    monkeypatch.setattr(session, "get_engine", MagicMock())
    monkeypatch.setattr(session, "close_engine", close_engine)
    monkeypatch.setattr(search_cli, "find_document", AsyncMock(return_value=DOCUMENT_ID))
    monkeypatch.setattr(retriever, "retrieve", AsyncMock(return_value=[result()]))

    search_cli.main(["waiting period", "--top-k", "3"])

    assert "chunk 25" in capsys.readouterr().out
    assert retriever.retrieve.await_args.args[-1] == 3
    close_engine.assert_awaited_once()


def test_search_command_reports_errors_without_a_traceback(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A friendly message and a non-zero exit."""
    monkeypatch.setattr(
        search_cli, "search", AsyncMock(side_effect=LookupError("No ready document found."))
    )

    with pytest.raises(SystemExit) as stopped:
        search_cli.main(["anything"])

    assert stopped.value.code == 2
    assert "No ready document found." in capsys.readouterr().err
