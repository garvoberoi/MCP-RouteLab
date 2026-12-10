"""Run the LLM judge over queries, compare it with a hand-labelled sheet, and filter queries."""

from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

from pydantic import BaseModel, ValidationError

from mcp_routelab.errors import DatasetError, GenerationError
from mcp_routelab.evaluation.judging import QueryJudge, Verdict
from mcp_routelab.logging_conf import get_logger
from mcp_routelab.models import EvalQuery, ToolRecord

logger = get_logger("evaluation.judgments")

VALID_VERDICTS = {"y", "n", "unsure"}


class Judgment(BaseModel):
    query_id: str
    verdict: Verdict
    reason: str


@dataclass
class JudgingSummary:
    judged: int = 0
    already_done: int = 0
    failed: int = 0


@dataclass
class Agreement:
    compared: int = 0
    agreed: int = 0
    confusion: Counter = field(default_factory=Counter)  # keys: (sheet verdict, judge verdict)
    disagreements: list[tuple[str, str, str]] = field(default_factory=list)

    @property
    def rate(self) -> float:
        return self.agreed / self.compared if self.compared else 0.0


def append_judgment(path: Path, judgment: Judgment) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(judgment.model_dump_json() + "\n")


def read_judgments(path: Path) -> dict[str, Judgment]:
    if not path.is_file():
        raise DatasetError(f"Judgments file not found: {path}")
    judgments: dict[str, Judgment] = {}
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                judgment = Judgment.model_validate_json(line)
            except ValidationError as exc:
                raise DatasetError(f"Invalid judgment on line {line_number} of {path}") from exc
            judgments[judgment.query_id] = judgment
    return judgments


def run_judging(
    queries: Sequence[EvalQuery],
    tools: Mapping[str, ToolRecord],
    judge: QueryJudge,
    output: Path,
) -> JudgingSummary:
    """Judge every query once, appending to output and skipping ids already judged."""
    done = set(read_judgments(output)) if output.exists() else set()
    summary = JudgingSummary()

    for query in queries:
        if query.query_id in done:
            summary.already_done += 1
            continue
        tool = tools[query.relevant_tool_ids[0]]
        try:
            result = judge.judge(query.query, tool)
        except GenerationError as exc:
            logger.warning("Skipping %s: %s", query.query_id, exc)
            summary.failed += 1
            continue

        append_judgment(
            output,
            Judgment(query_id=query.query_id, verdict=result.verdict, reason=result.reason),
        )
        summary.judged += 1
        if summary.judged % 25 == 0:
            logger.info("Judged %d queries so far", summary.judged)

    return summary


def compare_with_sheet(judgments: Mapping[str, Judgment], sheet: Mapping[str, str]) -> Agreement:
    """Compare the judge with hand labels. Unlabelled or unjudged rows are ignored."""
    agreement = Agreement()
    for query_id, human in sheet.items():
        if not human or query_id not in judgments:
            continue
        judge = judgments[query_id].verdict
        agreement.compared += 1
        agreement.confusion[(human, judge)] += 1
        if human == judge:
            agreement.agreed += 1
        else:
            agreement.disagreements.append((query_id, human, judge))
    return agreement


def filter_queries(
    queries: Sequence[EvalQuery], judgments: Mapping[str, Judgment], drop: set[str]
) -> list[EvalQuery]:
    """Keep queries whose judged verdict is not in drop. Every query must have a judgment."""
    unknown = drop - VALID_VERDICTS
    if unknown:
        raise ValueError(f"Unknown verdicts to drop: {sorted(unknown)}")
    missing = [q.query_id for q in queries if q.query_id not in judgments]
    if missing:
        raise DatasetError(f"{len(missing)} queries have no judgment; run judge-queries first")
    return [q for q in queries if judgments[q.query_id].verdict not in drop]
