"""Retrieval metrics: hit rate at k and mean reciprocal rank."""

from collections.abc import Iterable, Sequence
from dataclasses import dataclass

from mcp_routelab.models import SearchHit

DEFAULT_KS = (1, 3, 5, 10)


def first_relevant_rank(hits: Sequence[SearchHit], relevant_tool_ids: Iterable[str]) -> int | None:
    """Rank of the best-placed correct tool in the results, or None if none was returned.

    Any tool in the answer key counts, because the tools in a key are interchangeable.
    """
    relevant = set(relevant_tool_ids)
    for hit in hits:
        if hit.tool_id in relevant:
            return hit.rank
    return None


@dataclass(frozen=True)
class MetricsSummary:
    n: int
    hit_at: dict[int, float]
    mrr: float


def summarize(ranks: Sequence[int | None], ks: Sequence[int] = DEFAULT_KS) -> MetricsSummary:
    """Summarise one rank per query. A None rank means the answer was not retrieved."""
    if not ranks:
        raise ValueError("Cannot summarise zero queries")

    n = len(ranks)
    hit_at = {k: sum(1 for r in ranks if r is not None and r <= k) / n for k in ks}
    mrr = sum(1.0 / r for r in ranks if r is not None) / n
    return MetricsSummary(n=n, hit_at=hit_at, mrr=mrr)
