"""Build retrievers by name, sharing indexes so that nothing is indexed twice."""

from collections.abc import Sequence

from mcp_routelab.config import Settings
from mcp_routelab.models import ToolRecord
from mcp_routelab.retrieval.base import Retriever
from mcp_routelab.retrieval.bm25 import BM25Retriever
from mcp_routelab.retrieval.dense import DenseRetriever
from mcp_routelab.retrieval.embedding import SentenceTransformerEncoder
from mcp_routelab.retrieval.hybrid import HybridRetriever

AVAILABLE = ("bm25", "dense", "hybrid")


def build_retrievers(
    names: Sequence[str], tools: Sequence[ToolRecord], settings: Settings
) -> list[Retriever]:
    """Return one retriever per requested name, in the same order."""
    unknown = [name for name in names if name not in AVAILABLE]
    if unknown:
        raise ValueError(f"Unknown retrievers {unknown}; choose from {list(AVAILABLE)}")

    built: dict[str, Retriever] = {}

    def get(name: str) -> Retriever:
        if name not in built:
            if name == "bm25":
                built[name] = BM25Retriever(tools)
            elif name == "dense":
                encoder = SentenceTransformerEncoder(settings.embedding_model)
                built[name] = DenseRetriever(tools, encoder)
            else:
                built[name] = HybridRetriever([get("bm25"), get("dense")])
        return built[name]

    return [get(name) for name in names]
