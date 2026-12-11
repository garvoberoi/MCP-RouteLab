import json

import pytest

from mcp_routelab.errors import DatasetError
from mcp_routelab.evaluation.runner import (
    evaluate_retriever,
    format_report,
    validate_queries,
    write_report,
)
from mcp_routelab.models import EvalQuery, SearchHit, ToolRecord
from mcp_routelab.retrieval.base import Retriever


class ScriptedRetriever(Retriever):
    """Returns a fixed ranking for each query text."""

    name = "scripted"

    def __init__(self, rankings):
        self._rankings = rankings

    def search(self, query, k):
        ids = self._rankings[query][:k]
        return [SearchHit(tool_id=t, score=1.0, rank=i) for i, t in enumerate(ids, start=1)]


def make_query(query_id, text, style, relevant):
    return EvalQuery(query_id=query_id, query=text, style=style, relevant_tool_ids=relevant)


QUERIES = [
    make_query("q0", "first", "casual", ["a"]),
    make_query("q1", "second", "vague", ["b"]),
]
RETRIEVER = ScriptedRetriever({"first": ["a", "x"], "second": ["x", "b"]})


def test_overall_and_per_style_scores():
    report = evaluate_retriever(RETRIEVER, QUERIES)
    assert report.ranks == {"q0": 1, "q1": 2}
    assert report.overall.hit_at[1] == 0.5
    assert report.overall.mrr == pytest.approx(0.75)
    assert report.by_style["casual"].hit_at[1] == 1.0
    assert report.by_style["vague"].hit_at[1] == 0.0
    assert report.by_style["vague"].hit_at[3] == 1.0


def test_depth_must_cover_the_largest_k():
    with pytest.raises(ValueError):
        evaluate_retriever(RETRIEVER, QUERIES, depth=5)


def test_no_queries_is_an_error():
    with pytest.raises(ValueError):
        evaluate_retriever(RETRIEVER, [])


def test_validation_catches_missing_tools_and_duplicate_ids():
    tool = ToolRecord(tool_id="a", server="s", name="n", description="d")
    with pytest.raises(DatasetError, match="not in the catalog"):
        validate_queries(QUERIES, {"a": tool})
    with pytest.raises(DatasetError, match="not unique"):
        validate_queries([QUERIES[0], QUERIES[0]], {"a": tool})


def test_report_text_lists_methods_metrics_and_styles():
    text = format_report([evaluate_retriever(RETRIEVER, QUERIES)])
    for expected in ("scripted", "hit@1", "hit@10", "MRR", "ms/query", "Style: casual", "n=2"):
        assert expected in text


def test_saved_results_can_be_read_back(tmp_path):
    report = evaluate_retriever(RETRIEVER, QUERIES)
    path = tmp_path / "out" / "results.json"
    write_report(path, [report], {"n_queries": 2})
    saved = json.loads(path.read_text(encoding="utf-8"))
    assert saved["metadata"]["n_queries"] == 2
    assert saved["results"]["scripted"]["overall"]["n"] == 2
    assert saved["results"]["scripted"]["ranks"] == {"q0": 1, "q1": 2}
