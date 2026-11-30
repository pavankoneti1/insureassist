"""Tests for vector search and the search command. The database and model are faked."""
import asyncio
import uuid
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
from sqlalchemy.dialects import postgresql

from app.db import session
from app.rag import embeddings, retriever, search_cli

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


def test_retrieve_embeds_the_trimmed_question(monkeypatch: pytest.MonkeyPatch) -> None:
    """The question is embedded and its vector searched."""
    embed = MagicMock(return_value=VECTOR)
    search = AsyncMock(return_value=[result()])
    monkeypatch.setattr(embeddings, "embed_query", embed)
    monkeypatch.setattr(retriever, "search_by_vector", search)

    results = asyncio.run(
        retriever.retrieve(AsyncMock(), DOCUMENT_ID, "  waiting period?  ", Path("m"))
    )

    assert results == [result()]
    embed.assert_called_once_with("waiting period?", Path("m"))
    assert search.await_args.args[1:] == (DOCUMENT_ID, VECTOR, retriever.DEFAULT_TOP_K)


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
        asyncio.run(retriever.retrieve(database, DOCUMENT_ID, question, Path("m"), top_k))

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
