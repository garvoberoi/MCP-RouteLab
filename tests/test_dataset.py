import pytest

from mcp_routelab.errors import DatasetError
from mcp_routelab.evaluation.dataset import read_queries, write_queries
from mcp_routelab.models import EvalQuery


def make_query(query_id="q1", **overrides) -> EvalQuery:
    fields = {
        "query_id": query_id,
        "query": "find my repos on github",
        "style": "casual",
        "relevant_tool_ids": ["GitHub::search_repositories"],
    }
    return EvalQuery(**{**fields, **overrides})


def test_round_trip(tmp_path):
    path = tmp_path / "queries.jsonl"
    queries = [make_query("q1"), make_query("q2", style="vague")]
    assert write_queries(path, queries) == 2
    assert read_queries(path) == queries


def test_blank_lines_are_ignored(tmp_path):
    path = tmp_path / "queries.jsonl"
    write_queries(path, [make_query()])
    path.write_text(path.read_text(encoding="utf-8") + "\n\n", encoding="utf-8")
    assert len(read_queries(path)) == 1


def test_missing_file_raises(tmp_path):
    with pytest.raises(DatasetError, match="not found"):
        read_queries(tmp_path / "nope.jsonl")


def test_invalid_line_reports_its_number(tmp_path):
    path = tmp_path / "queries.jsonl"
    write_queries(path, [make_query()])
    path.write_text(path.read_text(encoding="utf-8") + '{"query_id": "bad"}\n', encoding="utf-8")
    with pytest.raises(DatasetError, match="line 2"):
        read_queries(path)


def test_a_query_needs_at_least_one_relevant_tool():
    with pytest.raises(ValueError):
        make_query(relevant_tool_ids=[])
