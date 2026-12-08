"""Reading and writing evaluation queries as JSON Lines (one query per line)."""

from collections.abc import Iterable
from pathlib import Path

from pydantic import ValidationError

from mcp_routelab.errors import DatasetError
from mcp_routelab.models import EvalQuery


def write_queries(path: Path, queries: Iterable[EvalQuery]) -> int:
    """Write queries to a JSONL file and return how many were written."""
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with path.open("w", encoding="utf-8") as handle:
        for query in queries:
            handle.write(query.model_dump_json() + "\n")
            count += 1
    return count


def read_queries(path: Path) -> list[EvalQuery]:
    """Read queries from a JSONL file, naming the line of any invalid entry."""
    if not path.is_file():
        raise DatasetError(f"Query file not found: {path}")

    queries: list[EvalQuery] = []
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                queries.append(EvalQuery.model_validate_json(line))
            except ValidationError as exc:
                raise DatasetError(f"Invalid query on line {line_number} of {path}") from exc
    return queries


def append_query(path: Path, query: EvalQuery) -> None:
    """Append one query to a JSONL file, creating it if needed."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(query.model_dump_json() + "\n")
