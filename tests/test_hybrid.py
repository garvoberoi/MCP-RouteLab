import pytest

from mcp_routelab.models import SearchHit
from mcp_routelab.retrieval.base import Retriever
from mcp_routelab.retrieval.hybrid import HybridRetriever


class FakeRetriever(Retriever):
    """Returns a fixed ranking and records how many results were requested."""

    def __init__(self, name: str, tool_ids: list[str]) -> None:
        self.name = name
        self._tool_ids = tool_ids
        self.requested_k: int | None = None

    def search(self, query: str, k: int) -> list[SearchHit]:
        self.requested_k = k
        return [
            SearchHit(tool_id=tool_id, score=1.0, rank=rank)
            for rank, tool_id in enumerate(self._tool_ids[:k], start=1)
        ]


def test_tools_ranked_well_by_both_rise_to_the_top():
    first = FakeRetriever("first", ["a", "b", "c"])
    second = FakeRetriever("second", ["b", "d", "a"])
    hits = HybridRetriever([first, second]).search("q", k=4)
    assert [hit.tool_id for hit in hits] == ["b", "a", "d", "c"]
    assert [hit.rank for hit in hits] == [1, 2, 3, 4]


def test_respects_k():
    first = FakeRetriever("first", ["a", "b", "c"])
    assert len(HybridRetriever([first]).search("q", k=2)) == 2


def test_ties_are_broken_by_tool_id():
    first = FakeRetriever("first", ["y"])
    second = FakeRetriever("second", ["x"])
    hits = HybridRetriever([first, second]).search("q", k=2)
    assert [hit.tool_id for hit in hits] == ["x", "y"]


def test_asks_each_retriever_for_more_than_k_candidates():
    first = FakeRetriever("first", ["a"])
    HybridRetriever([first], candidates=50).search("q", k=3)
    assert first.requested_k == 50


def test_requires_at_least_one_retriever():
    with pytest.raises(ValueError):
        HybridRetriever([])


def test_invalid_k_is_rejected():
    with pytest.raises(ValueError):
        HybridRetriever([FakeRetriever("first", ["a"])]).search("q", k=0)
