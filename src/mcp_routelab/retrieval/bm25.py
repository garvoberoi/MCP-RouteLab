"""Lexical retrieval with BM25."""

from collections.abc import Sequence

import numpy as np
from rank_bm25 import BM25Okapi

from mcp_routelab.models import SearchHit, ToolRecord
from mcp_routelab.retrieval.base import Retriever, validate_k
from mcp_routelab.retrieval.tokenize import tokenize


class BM25Retriever(Retriever):
    name = "bm25"

    def __init__(self, tools: Sequence[ToolRecord]) -> None:
        if not tools:
            raise ValueError("Cannot index an empty catalog")
        self._tool_ids = [tool.tool_id for tool in tools]
        self._index = BM25Okapi([tokenize(tool.search_text) for tool in tools])

    def search(self, query: str, k: int) -> list[SearchHit]:
        validate_k(k)
        tokens = tokenize(query)
        if not tokens:
            return []

        scores = np.asarray(self._index.get_scores(tokens))
        # A stable sort keeps catalog order for equal scores, so results are deterministic.
        order = np.argsort(-scores, kind="stable")[:k]
        return [
            SearchHit(tool_id=self._tool_ids[i], score=float(scores[i]), rank=rank)
            for rank, i in enumerate(order, start=1)
            if scores[i] > 0
        ]
