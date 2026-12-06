"""The interface every retrieval strategy implements."""

from abc import ABC, abstractmethod

from mcp_routelab.models import SearchHit


class Retriever(ABC):
    """Ranks catalog tools for a natural-language query."""

    name: str

    @abstractmethod
    def search(self, query: str, k: int) -> list[SearchHit]:
        """Return up to k hits, best first, with 1-based ranks."""


def validate_k(k: int) -> None:
    if k < 1:
        raise ValueError("k must be at least 1")
