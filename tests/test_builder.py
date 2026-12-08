from mcp_routelab.errors import GenerationError
from mcp_routelab.evaluation.builder import build_queries
from mcp_routelab.evaluation.dataset import read_queries
from mcp_routelab.evaluation.sampler import EvalTarget
from mcp_routelab.models import ToolRecord


class ScriptedGenerator:
    """Returns scripted replies in order, and records every call."""

    def __init__(self, replies):
        self.replies = list(replies)
        self.calls = []

    def generate(self, tool, style, avoid=None):
        self.calls.append((tool.tool_id, style, avoid))
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply


def target(name: str) -> EvalTarget:
    tool = ToolRecord(
        tool_id=f"s::{name}", server="s", name=name, description="Does a thing for the user."
    )
    return EvalTarget(tool=tool, relevant_tool_ids=[tool.tool_id])


def test_writes_one_query_per_target_with_rotating_styles(tmp_path):
    out = tmp_path / "q.jsonl"
    generator = ScriptedGenerator(["first request", "second request", "third request"])
    summary = build_queries([target("a"), target("b"), target("c")], generator, out)

    queries = read_queries(out)
    assert summary.generated == 3
    assert [q.style for q in queries] == ["precise", "casual", "vague"]
    assert [q.query_id for q in queries] == ["g0000", "g0001", "g0002"]
    assert queries[0].relevant_tool_ids == ["s::a"]


def test_rerun_skips_queries_already_in_the_file(tmp_path):
    out = tmp_path / "q.jsonl"
    build_queries([target("a"), target("b")], ScriptedGenerator(["one", "two"]), out)

    generator = ScriptedGenerator(["three"])
    summary = build_queries([target("a"), target("b"), target("c")], generator, out)

    assert summary.already_done == 2
    assert summary.generated == 1
    assert len(generator.calls) == 1
    assert len(read_queries(out)) == 3


def test_a_copied_tool_name_is_retried_with_an_avoid_hint(tmp_path):
    out = tmp_path / "q.jsonl"
    generator = ScriptedGenerator(["please extract web data now", "grab the table off this site"])
    summary = build_queries([target("extract-web-data")], generator, out)

    assert summary.generated == 1
    assert read_queries(out)[0].query == "grab the table off this site"
    assert generator.calls[1][2] == "extract web data"


def test_query_is_dropped_when_every_attempt_copies_the_name(tmp_path):
    out = tmp_path / "q.jsonl"
    generator = ScriptedGenerator(["extract web data"] * 3)
    summary = build_queries([target("extract-web-data")], generator, out)

    assert summary.dropped_for_leaks == 1
    assert not out.exists()


def test_generation_failure_is_skipped_and_the_run_continues(tmp_path):
    out = tmp_path / "q.jsonl"
    generator = ScriptedGenerator([GenerationError("bad output"), "a fine request"])
    summary = build_queries([target("a"), target("b")], generator, out)

    assert summary.failed == 1
    assert summary.generated == 1
    assert read_queries(out)[0].query_id == "g0001"
