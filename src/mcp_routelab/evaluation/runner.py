"""Run retrievers over an evaluation set and summarise how well each one finds the right tool."""

import json
import time
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

from mcp_routelab.errors import DatasetError
from mcp_routelab.evaluation.metrics import (
    DEFAULT_KS,
    MetricsSummary,
    first_relevant_rank,
    summarize,
)
from mcp_routelab.models import EvalQuery, ToolRecord
from mcp_routelab.retrieval.base import Retriever


@dataclass(frozen=True)
class RetrieverReport:
    name: str
    overall: MetricsSummary
    by_style: dict[str, MetricsSummary]
    ranks: dict[str, int | None]  # per query, kept for failure analysis
    ms_per_query: float


def validate_queries(queries: Sequence[EvalQuery], tools: Mapping[str, ToolRecord]) -> None:
    """Fail early if ids repeat or an answer-key tool is missing from the catalog."""
    ids = [query.query_id for query in queries]
    if len(ids) != len(set(ids)):
        raise DatasetError("Query ids are not unique")
    missing = sorted({t for q in queries for t in q.relevant_tool_ids if t not in tools})
    if missing:
        raise DatasetError(
            f"{len(missing)} answer-key tools are not in the catalog, e.g. {missing[:3]}"
        )


def evaluate_retriever(
    retriever: Retriever, queries: Sequence[EvalQuery], depth: int = 20
) -> RetrieverReport:
    """Search every query and record the rank of the first correct tool."""
    if not queries:
        raise ValueError("No queries to evaluate")
    if depth < max(DEFAULT_KS):
        raise ValueError(f"depth must be at least {max(DEFAULT_KS)}")

    ranks: dict[str, int | None] = {}
    started = time.perf_counter()
    for query in queries:
        hits = retriever.search(query.query, depth)
        ranks[query.query_id] = first_relevant_rank(hits, query.relevant_tool_ids)
    elapsed = time.perf_counter() - started

    ranks_by_style: dict[str, list[int | None]] = defaultdict(list)
    for query in queries:
        ranks_by_style[query.style].append(ranks[query.query_id])

    return RetrieverReport(
        name=retriever.name,
        overall=summarize(list(ranks.values())),
        by_style={style: summarize(values) for style, values in sorted(ranks_by_style.items())},
        ranks=ranks,
        ms_per_query=1000 * elapsed / len(queries),
    )


def _header(ks: Sequence[int], with_latency: bool) -> str:
    cells = "".join(f"{'hit@' + str(k):>7}" for k in ks)
    return f"{'method':<10}{cells}{'MRR':>8}" + (f"{'ms/query':>10}" if with_latency else "")


def _row(label: str, summary: MetricsSummary, ks: Sequence[int], ms: float | None = None) -> str:
    cells = "".join(f"{summary.hit_at[k]:>7.3f}" for k in ks)
    return f"{label:<10}{cells}{summary.mrr:>8.3f}" + (f"{ms:>10.1f}" if ms is not None else "")


def format_report(reports: Sequence[RetrieverReport]) -> str:
    """Plain-text tables: overall, then one table per question style."""
    ks = sorted(reports[0].overall.hit_at)
    lines = [f"All questions (n={reports[0].overall.n})", _header(ks, True)]
    lines += [_row(r.name, r.overall, ks, r.ms_per_query) for r in reports]
    for style in sorted(reports[0].by_style):
        lines += ["", f"Style: {style} (n={reports[0].by_style[style].n})", _header(ks, False)]
        lines += [_row(r.name, r.by_style[style], ks) for r in reports]
    return "\n".join(lines)


def write_report(
    path: Path, reports: Sequence[RetrieverReport], metadata: Mapping[str, object]
) -> None:
    """Save the results, including per-query ranks, as JSON."""
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"metadata": dict(metadata), "results": {r.name: asdict(r) for r in reports}}
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
