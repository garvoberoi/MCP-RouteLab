"""A hand-review sheet: a random sample of queries for a person to label."""

import csv
import random
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from mcp_routelab.errors import DatasetError
from mcp_routelab.models import EvalQuery, ToolRecord

COLUMNS = ["query_id", "style", "query", "target_tool", "target_description", "verdict", "note"]
VALID_VERDICTS = {"y", "n", "unsure"}


@dataclass
class ReviewSummary:
    reviewed: int
    correct: int
    incorrect: int
    unsure: int
    unlabelled: int


def write_review_sheet(
    queries: Sequence[EvalQuery],
    tools: Mapping[str, ToolRecord],
    path: Path,
    n: int,
    seed: int = 0,
) -> int:
    """Write a random sample of queries to a CSV for hand labelling; return its size."""
    sample = random.Random(seed).sample(list(queries), k=min(n, len(queries)))
    path.parent.mkdir(parents=True, exist_ok=True)
    # utf-8-sig lets Excel open the file with the right encoding.
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=COLUMNS)
        writer.writeheader()
        for query in sample:
            tool = tools[query.relevant_tool_ids[0]]
            writer.writerow(
                {
                    "query_id": query.query_id,
                    "style": query.style,
                    "query": query.query,
                    "target_tool": tool.tool_id,
                    "target_description": tool.description,
                    "verdict": "",
                    "note": "",
                }
            )
    return len(sample)


def read_review_sheet(path: Path) -> dict[str, str]:
    """Return {query_id: verdict}, with an empty string for rows not yet labelled."""
    if not path.is_file():
        raise DatasetError(f"Review sheet not found: {path}")

    verdicts: dict[str, str] = {}
    with path.open(encoding="utf-8-sig", newline="") as handle:
        for line_number, row in enumerate(csv.DictReader(handle), start=2):
            verdict = (row.get("verdict") or "").strip().lower()
            if verdict and verdict not in VALID_VERDICTS:
                raise DatasetError(f"Invalid verdict {verdict!r} on line {line_number} of {path}")
            verdicts[row["query_id"]] = verdict
    return verdicts


def summarize_review(verdicts: Mapping[str, str]) -> ReviewSummary:
    values = list(verdicts.values())
    unlabelled = values.count("")
    return ReviewSummary(
        reviewed=len(values) - unlabelled,
        correct=values.count("y"),
        incorrect=values.count("n"),
        unsure=values.count("unsure"),
        unlabelled=unlabelled,
    )
