import csv

import pytest

from mcp_routelab.errors import DatasetError
from mcp_routelab.evaluation.review import (
    read_review_sheet,
    summarize_review,
    write_review_sheet,
)
from mcp_routelab.models import EvalQuery, ToolRecord

TOOL = ToolRecord(tool_id="s::run", server="s", name="run", description="Runs a job for the user.")


def make_queries(n):
    return [
        EvalQuery(
            query_id=f"q{i}",
            query=f"request number {i}",
            style="casual",
            relevant_tool_ids=["s::run"],
        )
        for i in range(n)
    ]


def sheet_with(tmp_path, verdicts):
    path = tmp_path / "sheet.csv"
    lines = ["query_id,style,query,target_tool,target_description,verdict,note"]
    lines += [f"q{i},casual,x,s::run,d,{v}," for i, v in enumerate(verdicts)]
    path.write_text("\n".join(lines), encoding="utf-8-sig")
    return path


def test_sheet_contains_a_sample_with_blank_verdicts(tmp_path):
    path = tmp_path / "sheet.csv"
    assert write_review_sheet(make_queries(10), {"s::run": TOOL}, path, n=4) == 4
    rows = list(csv.DictReader(path.open(encoding="utf-8-sig")))
    assert len(rows) == 4
    assert all(r["verdict"] == "" and r["target_tool"] == "s::run" for r in rows)


def test_sample_is_deterministic_and_capped_at_the_dataset_size(tmp_path):
    tools = {"s::run": TOOL}
    first, second = tmp_path / "a.csv", tmp_path / "b.csv"
    write_review_sheet(make_queries(20), tools, first, n=5, seed=3)
    write_review_sheet(make_queries(20), tools, second, n=5, seed=3)
    assert first.read_text(encoding="utf-8-sig") == second.read_text(encoding="utf-8-sig")
    assert write_review_sheet(make_queries(3), tools, tmp_path / "c.csv", n=50) == 3


def test_summary_counts_each_verdict(tmp_path):
    path = sheet_with(tmp_path, ["y", "y", "n", "unsure", ""])
    summary = summarize_review(read_review_sheet(path))
    assert (summary.reviewed, summary.correct, summary.incorrect) == (4, 2, 1)
    assert (summary.unsure, summary.unlabelled) == (1, 1)


def test_verdicts_ignore_case_and_spaces(tmp_path):
    path = sheet_with(tmp_path, [" Y ", "N"])
    assert read_review_sheet(path) == {"q0": "y", "q1": "n"}


def test_invalid_verdict_reports_its_line(tmp_path):
    path = sheet_with(tmp_path, ["maybe"])
    with pytest.raises(DatasetError, match="line 2"):
        read_review_sheet(path)


def test_missing_sheet_raises(tmp_path):
    with pytest.raises(DatasetError, match="not found"):
        read_review_sheet(tmp_path / "nope.csv")
