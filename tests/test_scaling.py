import json

import pytest

from mcp_routelab.errors import DatasetError
from mcp_routelab.evaluation.scaling import (
    format_scaling,
    run_scaling,
    subset_catalog,
    write_scaling,
)
from mcp_routelab.models import EvalQuery, SearchHit, ToolRecord
from mcp_routelab.retrieval.base import Retriever

TOOLS = [
    ToolRecord(tool_id=f"t{i:02d}", server="s", name=f"tool{i}", description="Does a thing.")
    for i in range(30)
]
QUERIES = [
    EvalQuery(query_id=f"q{i}", query="x", style="casual", relevant_tool_ids=[f"t{i:02d}"])
    for i in range(3)
]


class FirstK(Retriever):
    """Returns catalog tools in order, so every answer is found at its position."""

    name = "firstk"

    def __init__(self, tools):
        self._ids = [tool.tool_id for tool in tools]

    def search(self, query, k):
        return [SearchHit(tool_id=t, score=1.0, rank=r) for r, t in enumerate(self._ids[:k], 1)]


def ids(tools):
    return {tool.tool_id for tool in tools}


def test_subset_always_contains_the_answer_tools_and_has_the_requested_size():
    subset = subset_catalog(TOOLS, QUERIES, size=10)
    assert len(subset) == 10
    assert {"t00", "t01", "t02"} <= ids(subset)


def test_smaller_subsets_are_nested_in_larger_ones():
    small = ids(subset_catalog(TOOLS, QUERIES, size=10))
    large = ids(subset_catalog(TOOLS, QUERIES, size=20))
    assert small < large


def test_subsets_are_deterministic_for_a_seed():
    assert ids(subset_catalog(TOOLS, QUERIES, 12, seed=4)) == ids(
        subset_catalog(TOOLS, QUERIES, 12, seed=4)
    )


def test_a_size_beyond_the_catalog_returns_everything():
    assert len(subset_catalog(TOOLS, QUERIES, size=500)) == 30


def test_a_size_below_the_answer_tools_is_an_error():
    with pytest.raises(DatasetError, match="below"):
        subset_catalog(TOOLS, QUERIES, size=2)


def test_scaling_runs_each_size_and_ends_with_the_full_catalog():
    points = run_scaling(TOOLS, QUERIES, [10, 20], lambda subset: [FirstK(subset)])
    assert [p.size for p in points] == [10, 20, 30]
    assert all(p.reports[0].overall.n == 3 for p in points)


def test_report_text_and_saved_json_cover_every_size():
    points = run_scaling(TOOLS, QUERIES, [10], lambda subset: [FirstK(subset)])
    text = format_scaling(points)
    assert "hit@5" in text and "MRR" in text and "firstk" in text
    assert "10" in text and "30" in text


def test_saved_scaling_results_can_be_read_back(tmp_path):
    points = run_scaling(TOOLS, QUERIES, [10], lambda subset: [FirstK(subset)])
    path = tmp_path / "out" / "scaling.json"
    write_scaling(path, points, {"seed": 0})
    saved = json.loads(path.read_text(encoding="utf-8"))
    assert set(saved["results"]) == {"10", "30"}
    assert "mrr" in saved["results"]["10"]["firstk"]
