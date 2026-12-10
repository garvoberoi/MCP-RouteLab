import pytest

from mcp_routelab.evaluation.judging import JudgeVerdict, LlmQueryJudge, build_judge_prompt
from mcp_routelab.models import ToolRecord

TOOL = ToolRecord(
    tool_id="Godot::add_node",
    server="Godot",
    name="add_node",
    description="Add nodes to existing scenes.",
    parameters={"scene": "(string) Scene path."},
)


class FakeClient:
    def __init__(self, reply):
        self.reply = reply
        self.schemas = []

    def generate(self, prompt, schema):
        self.schemas.append(schema)
        return self.reply


def test_prompt_contains_the_request_the_tool_and_the_rubric():
    prompt = build_judge_prompt("add a character to my scene", TOOL)
    for expected in (
        "add a character to my scene",
        "server: Godot",
        "name: add_node",
        "inputs: scene",
        "unsure:",
        "<request>",
        "<tool>",
    ):
        assert expected in prompt


def test_judge_returns_the_clients_verdict():
    verdict = JudgeVerdict(verdict="n", reason="different meaning")
    client = FakeClient(verdict)
    assert LlmQueryJudge(client).judge("q", TOOL) == verdict
    assert client.schemas == [JudgeVerdict]


def test_verdict_must_be_y_n_or_unsure():
    with pytest.raises(ValueError):
        JudgeVerdict(verdict="maybe", reason="x")
