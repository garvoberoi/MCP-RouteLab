import pytest

from mcp_routelab.models import ToolRecord
from mcp_routelab.retrieval.bm25 import BM25Retriever


def test_ranks_the_relevant_tool_first(sample_tools):
    hits = BM25Retriever(sample_tools).search("extract data from a web page", k=3)
    assert hits[0].tool_id == "web::extract-web-data"
    assert hits[0].rank == 1


def test_matches_words_inside_hyphenated_names(sample_tools):
    hits = BM25Retriever(sample_tools).search("sql", k=3)
    assert [hit.tool_id for hit in hits] == ["db::run-sql-query"]


def test_respects_k(sample_tools):
    assert len(BM25Retriever(sample_tools).search("file data", k=1)) == 1


def test_query_without_overlap_returns_nothing(sample_tools):
    assert BM25Retriever(sample_tools).search("quantum entanglement", k=5) == []


def test_blank_query_returns_nothing(sample_tools):
    assert BM25Retriever(sample_tools).search("   ", k=5) == []


def test_invalid_k_is_rejected(sample_tools):
    with pytest.raises(ValueError):
        BM25Retriever(sample_tools).search("file", k=0)


def test_empty_catalog_is_rejected():
    with pytest.raises(ValueError):
        BM25Retriever([])


def test_equal_scores_keep_catalog_order(sample_tools):
    twins = [
        ToolRecord(
            tool_id=f"zoo::translate-{i}",
            server="zoo",
            name=f"translate-{i}",
            description="Translates zebra text.",
        )
        for i in (1, 2)
    ]
    hits = BM25Retriever([*sample_tools, *twins]).search("zebra", k=5)
    assert [hit.tool_id for hit in hits] == ["zoo::translate-1", "zoo::translate-2"]
