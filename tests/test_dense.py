import sys

import numpy as np
import pytest

from mcp_routelab.errors import MissingDependencyError
from mcp_routelab.retrieval.dense import DenseRetriever
from mcp_routelab.retrieval.embedding import SentenceTransformerEncoder
from mcp_routelab.retrieval.tokenize import tokenize

VOCAB = ["file", "read", "web", "data", "extract", "sql", "query", "email", "send", "event"]


class KeywordEncoder:
    """Deterministic stand-in for a model: counts vocabulary words."""

    def encode(self, texts):
        return np.array(
            [[tokenize(text).count(word) for word in VOCAB] for text in texts],
            dtype=np.float32,
        )


def test_ranks_the_semantically_closest_tool_first(sample_tools):
    retriever = DenseRetriever(sample_tools, KeywordEncoder())
    hits = retriever.search("extract web data", k=3)
    assert hits[0].tool_id == "web::extract-web-data"
    assert [hit.rank for hit in hits] == [1, 2, 3]


def test_identical_text_scores_one(sample_tools):
    retriever = DenseRetriever(sample_tools, KeywordEncoder())
    hits = retriever.search(sample_tools[0].search_text, k=1)
    assert hits[0].tool_id == sample_tools[0].tool_id
    assert hits[0].score == pytest.approx(1.0)


def test_always_returns_k_hits_even_without_overlap(sample_tools):
    retriever = DenseRetriever(sample_tools, KeywordEncoder())
    assert len(retriever.search("quantum entanglement", k=3)) == 3


def test_blank_query_returns_nothing(sample_tools):
    assert DenseRetriever(sample_tools, KeywordEncoder()).search("  ", k=3) == []


def test_empty_catalog_is_rejected():
    with pytest.raises(ValueError):
        DenseRetriever([], KeywordEncoder())


def test_missing_dependency_gives_a_helpful_error(monkeypatch):
    monkeypatch.setitem(sys.modules, "sentence_transformers", None)
    with pytest.raises(MissingDependencyError, match="embeddings"):
        SentenceTransformerEncoder("any-model")
