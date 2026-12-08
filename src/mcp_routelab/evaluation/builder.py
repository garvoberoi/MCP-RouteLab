"""Build the generated evaluation dataset: one question per sampled tool, resumable."""

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import get_args

from mcp_routelab.errors import GenerationError
from mcp_routelab.evaluation.dataset import append_query, read_queries
from mcp_routelab.evaluation.generation import QueryGenerator, leaks_tool_name
from mcp_routelab.evaluation.sampler import EvalTarget
from mcp_routelab.logging_conf import get_logger
from mcp_routelab.models import EvalQuery, QueryStyle
from mcp_routelab.retrieval.tokenize import tokenize

logger = get_logger("evaluation.builder")

STYLES: tuple[QueryStyle, ...] = get_args(QueryStyle)


@dataclass
class BuildSummary:
    generated: int = 0
    already_done: int = 0
    dropped_for_leaks: int = 0
    failed: int = 0


def _generate_without_leak(
    generator: QueryGenerator, target: EvalTarget, style: QueryStyle, max_leak_retries: int
) -> str | None:
    """Return a query that does not copy the tool's name, or None if every try leaked."""
    avoid = None
    for _ in range(max_leak_retries + 1):
        text = generator.generate(target.tool, style, avoid)
        if not leaks_tool_name(text, target.tool):
            return text
        avoid = " ".join(tokenize(target.tool.name))
    return None


def build_queries(
    targets: Sequence[EvalTarget],
    generator: QueryGenerator,
    output: Path,
    *,
    max_leak_retries: int = 2,
) -> BuildSummary:
    """Generate one query per target, appending to output and skipping ids already present."""
    done = {query.query_id for query in read_queries(output)} if output.exists() else set()
    summary = BuildSummary()

    for index, target in enumerate(targets):
        query_id = f"g{index:04d}"
        if query_id in done:
            summary.already_done += 1
            continue

        style = STYLES[index % len(STYLES)]
        try:
            text = _generate_without_leak(generator, target, style, max_leak_retries)
        except GenerationError as exc:
            logger.warning("Skipping %s: %s", target.tool.tool_id, exc)
            summary.failed += 1
            continue

        if text is None:
            logger.warning("Dropping %s: every attempt copied the tool name", target.tool.tool_id)
            summary.dropped_for_leaks += 1
            continue

        append_query(
            output,
            EvalQuery(
                query_id=query_id,
                query=text,
                style=style,
                relevant_tool_ids=target.relevant_tool_ids,
                source="generated",
            ),
        )
        summary.generated += 1
        if summary.generated % 25 == 0:
            logger.info("Generated %d queries so far", summary.generated)

    return summary
