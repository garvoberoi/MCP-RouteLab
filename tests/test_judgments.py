import pytest

from mcp_routelab.errors import DatasetError, GenerationError
from mcp_routelab.evaluation.judging import JudgeVerdict
from mcp_routelab.evaluation.judgments import (
    Judgment,
    compare_with_sheet,
    filter_queries,
    read_judgments,
    run_judging,
)
from mcp_routelab.models import EvalQuery, ToolRecord

TOOL = ToolRecord(tool_id="s::run", server="s", name="run", description="Runs a job.")
TOOLS = {"s::run": TOOL}


def make_queries(n):
    return [
        EvalQuery(
            query_id=f"q{i}", query=f"request {i}", style="casual", relevant_tool_ids=["s::run"]
        )
        for i in range(n)
    ]


class ScriptedJudge:
    def __init__(self, replies):
        self.replies = list(replies)

    def judge(self, query, tool):
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return JudgeVerdict(verdict=reply, reason=f"because {reply}")


def judgments(**verdicts):
    return {qid: Judgment(query_id=qid, verdict=v, reason="r") for qid, v in verdicts.items()}


def test_judges_every_query_and_saves_verdicts(tmp_path):
    out = tmp_path / "j.jsonl"
    summary = run_judging(make_queries(3), TOOLS, ScriptedJudge(["y", "n", "unsure"]), out)
    saved = read_judgments(out)
    assert summary.judged == 3
    assert [saved[f"q{i}"].verdict for i in range(3)] == ["y", "n", "unsure"]


def test_rerun_skips_queries_already_judged(tmp_path):
    out = tmp_path / "j.jsonl"
    run_judging(make_queries(2), TOOLS, ScriptedJudge(["y", "y"]), out)
    summary = run_judging(make_queries(3), TOOLS, ScriptedJudge(["n"]), out)
    assert (summary.already_done, summary.judged) == (2, 1)
    assert len(read_judgments(out)) == 3


def test_a_failed_judgment_is_skipped_and_counted(tmp_path):
    out = tmp_path / "j.jsonl"
    summary = run_judging(make_queries(2), TOOLS, ScriptedJudge([GenerationError("bad"), "y"]), out)
    assert (summary.failed, summary.judged) == (1, 1)
    assert list(read_judgments(out)) == ["q1"]


def test_invalid_judgment_line_reports_its_number(tmp_path):
    path = tmp_path / "j.jsonl"
    path.write_text('{"query_id": "q0"}\n', encoding="utf-8")
    with pytest.raises(DatasetError, match="line 1"):
        read_judgments(path)


def test_compare_counts_agreement_and_lists_disagreements():
    result = compare_with_sheet(
        judgments(q0="y", q1="n", q2="y"), {"q0": "y", "q1": "y", "q2": "y"}
    )
    assert (result.compared, result.agreed) == (3, 2)
    assert result.confusion[("y", "n")] == 1
    assert result.disagreements == [("q1", "y", "n")]
    assert result.rate == pytest.approx(2 / 3)


def test_compare_ignores_unlabelled_and_unjudged_rows():
    result = compare_with_sheet(judgments(q0="y"), {"q0": "", "q1": "y"})
    assert result.compared == 0
    assert result.rate == 0.0


def test_filter_drops_the_requested_verdicts():
    queries = make_queries(3)
    kept = filter_queries(queries, judgments(q0="y", q1="n", q2="unsure"), {"n"})
    assert [q.query_id for q in kept] == ["q0", "q2"]
    kept = filter_queries(queries, judgments(q0="y", q1="n", q2="unsure"), {"n", "unsure"})
    assert [q.query_id for q in kept] == ["q0"]


def test_filter_requires_a_judgment_for_every_query():
    with pytest.raises(DatasetError, match="no judgment"):
        filter_queries(make_queries(2), judgments(q0="y"), {"n"})


def test_filter_rejects_unknown_verdicts():
    with pytest.raises(ValueError):
        filter_queries(make_queries(1), judgments(q0="y"), {"bad"})
