import json

import pytest

from mcp_routelab.errors import DatasetError
from mcp_routelab.evaluation.misses import (
    format_miss,
    load_ranks,
    missed_query_ids,
    sample_missed,
)
from mcp_routelab.models import EvalQuery, SearchHit, ToolRecord


def make_query(i):
    return EvalQuery(
        query_id=f"q{i}", query=f"request {i}", style="vague", relevant_tool_ids=[f"s::t{i}"]
    )


QUERIES = [make_query(i) for i in range(6)]
TOOLS = {
    f"s::t{i}": ToolRecord(
        tool_id=f"s::t{i}", server="s", name=f"t{i}", description=f"Description {i}."
    )
    for i in range(6)
}
RANKS = {
    "dense": {"q0": 1, "q1": None, "q2": 7, "q3": 3, "q4": None, "q5": 6},
    "bm25": {"q0": 2, "q1": None, "q2": 1, "q3": None, "q4": 9, "q5": None},
}


def test_missed_ids_are_those_outside_the_top_k():
    assert missed_query_ids(RANKS["dense"], 5) == ["q1", "q2", "q4", "q5"]
    assert missed_query_ids(RANKS["dense"], 10) == ["q1", "q4"]


def test_sample_counts_misses_and_shared_misses():
    sample = sample_missed(QUERIES, RANKS, "dense", k=5, n=10)
    assert sample.total_questions == 6
    assert sample.total_missed == 4
    assert sample.missed_by_all == 3
    assert [q.query_id for q in sample.sampled] == ["q1", "q2", "q4", "q5"]


def test_sample_is_deterministic_and_respects_n():
    first = sample_missed(QUERIES, RANKS, "dense", k=5, n=2, seed=3)
    second = sample_missed(QUERIES, RANKS, "dense", k=5, n=2, seed=3)
    assert len(first.sampled) == 2
    assert first.sampled == second.sampled


def test_unknown_method_and_mismatched_queries_are_rejected():
    with pytest.raises(DatasetError, match="No results"):
        sample_missed(QUERIES, RANKS, "magic", k=5, n=3)
    with pytest.raises(DatasetError, match="different query file"):
        sample_missed(QUERIES[:3], RANKS, "dense", k=5, n=3)


def test_load_ranks_reads_a_results_file(tmp_path):
    path = tmp_path / "benchmark.json"
    payload = {"metadata": {}, "results": {"dense": {"ranks": {"q0": 1, "q1": None}}}}
    path.write_text(json.dumps(payload), encoding="utf-8")
    assert load_ranks(path) == {"dense": {"q0": 1, "q1": None}}
    with pytest.raises(DatasetError, match="not found"):
        load_ranks(tmp_path / "nope.json")


def test_formatted_miss_shows_request_correct_tool_and_results():
    hits = [SearchHit(tool_id="s::t2", score=1.0, rank=1)]
    text = format_miss(1, 4, QUERIES[1], TOOLS, hits, RANKS, "dense")
    assert "[1/4] q1 (vague)" in text
    assert "dense: not found" in text and "bm25: not found" in text
    assert "request: request 1" in text
    assert "correct: s::t1 - Description 1." in text
    assert "1. s::t2 - Description 2." in text
