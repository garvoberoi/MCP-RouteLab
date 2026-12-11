"""Failure analysis: sample the questions a retriever misses and show what it returned instead."""

import json
import random
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from mcp_routelab.errors import DatasetError
from mcp_routelab.models import EvalQuery, SearchHit, ToolRecord

DESCRIPTION_CHARS = 110

Ranks = Mapping[str, int | None]


@dataclass(frozen=True)
class MissSample:
    sampled: list[EvalQuery]
    total_questions: int
    total_missed: int
    missed_by_all: int


def load_ranks(path: Path) -> dict[str, dict[str, int | None]]:
    """Read per-question ranks, as {method: {query id: rank or None}}, from a results file."""
    if not path.is_file():
        raise DatasetError(f"Results file not found: {path}")
    results = json.loads(path.read_text(encoding="utf-8"))["results"]
    return {name: dict(report["ranks"]) for name, report in results.items()}


def _is_miss(rank: int | None, k: int) -> bool:
    return rank is None or rank > k


def missed_query_ids(ranks: Ranks, k: int) -> list[str]:
    """Ids of the questions whose correct tool is not in the top k, in sorted order."""
    return sorted(query_id for query_id, rank in ranks.items() if _is_miss(rank, k))


def sample_missed(
    queries: Sequence[EvalQuery],
    ranks_by_method: Mapping[str, Ranks],
    method: str,
    k: int,
    n: int,
    seed: int = 0,
) -> MissSample:
    """Draw up to n of the method's misses at random, and count how many every method misses."""
    if method not in ranks_by_method:
        raise DatasetError(f"No results for {method!r}; the file has {sorted(ranks_by_method)}")
    if set(ranks_by_method[method]) != {query.query_id for query in queries}:
        raise DatasetError("The results were produced from a different query file")

    missed = missed_query_ids(ranks_by_method[method], k)
    by_all = [
        query_id
        for query_id in missed
        if all(_is_miss(ranks.get(query_id), k) for ranks in ranks_by_method.values())
    ]
    chosen = sorted(random.Random(seed).sample(missed, k=min(n, len(missed))))
    by_id = {query.query_id: query for query in queries}
    return MissSample(
        sampled=[by_id[query_id] for query_id in chosen],
        total_questions=len(queries),
        total_missed=len(missed),
        missed_by_all=len(by_all),
    )


def _brief(tool: ToolRecord) -> str:
    text = tool.description.replace("\n", " ")
    if len(text) > DESCRIPTION_CHARS:
        text = text[: DESCRIPTION_CHARS - 3] + "..."
    return f"{tool.tool_id} - {text}"


def _rank_text(rank: int | None) -> str:
    return "not found" if rank is None else f"rank {rank}"


def format_miss(
    position: int,
    total: int,
    query: EvalQuery,
    tools: Mapping[str, ToolRecord],
    hits: Sequence[SearchHit],
    ranks_by_method: Mapping[str, Ranks],
    method: str,
) -> str:
    """One miss as text: the request, the correct tool, and what the method returned instead."""
    outcomes = ", ".join(
        f"{name}: {_rank_text(ranks.get(query.query_id))}"
        for name, ranks in ranks_by_method.items()
    )
    lines = [f"[{position}/{total}] {query.query_id} ({query.style})  {outcomes}"]
    lines.append(f"  request: {query.query}")
    lines += [f"  correct: {_brief(tools[tool_id])}" for tool_id in query.relevant_tool_ids]
    lines.append(f"  {method} returned:")
    lines += [f"    {hit.rank}. {_brief(tools[hit.tool_id])}" for hit in hits]
    return "\n".join(lines)
