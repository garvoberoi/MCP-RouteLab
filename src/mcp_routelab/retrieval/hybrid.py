"""Hybrid retrieval: fuse several retrievers' rankings with reciprocal rank fusion."""

from collections.abc import Sequence

from mcp_routelab.models import SearchHit
from mcp_routelab.retrieval.base import Retriever, validate_k

RRF_K = 60


class HybridRetriever(Retriever):
    name = "hybrid"

    def __init__(
        self,
        retrievers: Sequence[Retriever],
        candidates: int = 50,
        rrf_k: int = RRF_K,
    ) -> None:
        if not retrievers:
            raise ValueError("Hybrid retrieval needs at least one retriever")
        self._retrievers = list(retrievers)
        self._candidates = candidates
        self._rrf_k = rrf_k

    def search(self, query: str, k: int) -> list[SearchHit]:
        validate_k(k)
        # Ask each retriever for more than k, so a tool one of them ranks 8th
        # can still be lifted into the top k by the other.
        depth = max(k, self._candidates)

        fused: dict[str, float] = {}
        for retriever in self._retrievers:
            for hit in retriever.search(query, depth):
                fused[hit.tool_id] = fused.get(hit.tool_id, 0.0) + 1.0 / (self._rrf_k + hit.rank)

        # Ties are broken by tool id, so results are deterministic.
        ranked = sorted(fused.items(), key=lambda item: (-item[1], item[0]))[:k]
        return [
            SearchHit(tool_id=tool_id, score=score, rank=rank)
            for rank, (tool_id, score) in enumerate(ranked, start=1)
        ]
