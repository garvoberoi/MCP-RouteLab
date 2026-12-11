"""Scaling experiment: how retrieval quality changes as the catalog grows."""

import json
import random
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

from mcp_routelab.errors import DatasetError
from mcp_routelab.evaluation.runner import RetrieverReport, evaluate_retriever
from mcp_routelab.models import EvalQuery, ToolRecord
from mcp_routelab.retrieval.base import Retriever

DEFAULT_SIZES = (300, 500, 1000, 2000)


def subset_catalog(
    tools: Sequence[ToolRecord], queries: Sequence[EvalQuery], size: int, seed: int = 0
) -> list[ToolRecord]:
    """Every tool the questions need, plus random distractors, up to the requested size.

    Distractors come from one seeded shuffle, so smaller catalogs are nested inside larger ones.
    """
    answers = {tool_id for query in queries for tool_id in query.relevant_tool_ids}
    if size < len(answers):
        raise DatasetError(f"Size {size} is below the {len(answers)} tools the questions need")

    distractors = sorted(tool.tool_id for tool in tools if tool.tool_id not in answers)
    random.Random(seed).shuffle(distractors)
    chosen = answers | set(distractors[: size - len(answers)])
    return [tool for tool in tools if tool.tool_id in chosen]


@dataclass(frozen=True)
class ScalingPoint:
    size: int
    reports: list[RetrieverReport]


def run_scaling(
    tools: Sequence[ToolRecord],
    queries: Sequence[EvalQuery],
    sizes: Sequence[int],
    build: Callable[[Sequence[ToolRecord]], list[Retriever]],
    depth: int = 20,
    seed: int = 0,
) -> list[ScalingPoint]:
    """Evaluate fresh retrievers on each catalog size, always ending with the full catalog."""
    points = []
    for size in sorted({*sizes, len(tools)}):
        subset = subset_catalog(tools, queries, size, seed)
        reports = [evaluate_retriever(retriever, queries, depth) for retriever in build(subset)]
        points.append(ScalingPoint(size=len(subset), reports=reports))
    return points


def _table(
    points: Sequence[ScalingPoint], title: str, value: Callable[[RetrieverReport], float]
) -> list[str]:
    names = [report.name for report in points[0].reports]
    lines = [title, f"{'tools':<8}" + "".join(f"{name:>9}" for name in names)]
    for point in points:
        lines.append(f"{point.size:<8}" + "".join(f"{value(r):>9.3f}" for r in point.reports))
    return lines


def format_scaling(points: Sequence[ScalingPoint]) -> str:
    n = points[0].reports[0].overall.n
    lines = [f"Quality as the catalog grows ({n} questions)", ""]
    lines += _table(points, "hit@5", lambda report: report.overall.hit_at[5])
    lines += [""] + _table(points, "MRR", lambda report: report.overall.mrr)
    return "\n".join(lines)


def write_scaling(
    path: Path, points: Sequence[ScalingPoint], metadata: Mapping[str, object]
) -> None:
    """Save the summary numbers per size and method as JSON, for plotting later."""
    path.parent.mkdir(parents=True, exist_ok=True)
    results = {
        str(point.size): {r.name: asdict(r.overall) for r in point.reports} for point in points
    }
    payload = {"metadata": dict(metadata), "results": results}
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
