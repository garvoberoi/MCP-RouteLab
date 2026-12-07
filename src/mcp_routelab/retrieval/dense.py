"""Semantic retrieval: rank tools by cosine similarity of embeddings."""

import time
from collections.abc import Sequence

import numpy as np

from mcp_routelab.logging_conf import get_logger
from mcp_routelab.models import SearchHit, ToolRecord
from mcp_routelab.retrieval.base import Retriever, validate_k
from mcp_routelab.retrieval.embedding import Encoder

logger = get_logger("retrieval.dense")


def _normalize(vectors: np.ndarray) -> np.ndarray:
    """Scale rows to unit length so a dot product equals cosine similarity."""
    vectors = np.atleast_2d(np.asarray(vectors, dtype=np.float32))
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    return vectors / np.where(norms == 0, 1.0, norms)


class DenseRetriever(Retriever):
    name = "dense"

    def __init__(self, tools: Sequence[ToolRecord], encoder: Encoder) -> None:
        if not tools:
            raise ValueError("Cannot index an empty catalog")
        self._tool_ids = [tool.tool_id for tool in tools]
        self._encoder = encoder

        started = time.perf_counter()
        self._matrix = _normalize(encoder.encode([tool.search_text for tool in tools]))
        logger.info("Indexed %d tools in %.1fs", len(tools), time.perf_counter() - started)

    def search(self, query: str, k: int) -> list[SearchHit]:
        validate_k(k)
        if not query.strip():
            return []

        query_vector = _normalize(self._encoder.encode([query]))[0]
        scores = self._matrix @ query_vector
        order = np.argsort(-scores, kind="stable")[:k]
        return [
            SearchHit(tool_id=self._tool_ids[i], score=float(scores[i]), rank=rank)
            for rank, i in enumerate(order, start=1)
        ]
