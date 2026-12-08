import pytest

from mcp_routelab.evaluation.sampler import group_equivalent, sample_targets
from mcp_routelab.models import ToolRecord

LONG = "Sends a message to a chat recipient."


def tool(server: str, name: str, description: str = LONG) -> ToolRecord:
    return ToolRecord(
        tool_id=f"{server}::{name}", server=server, name=name, description=description
    )


def test_identical_tools_are_grouped_as_equivalent():
    twins = [tool("a", "send-message"), tool("b", "send_message", LONG.upper())]
    assert len(group_equivalent(twins)) == 1


def test_twins_appear_once_and_both_count_as_correct():
    tools = [tool("a", "send-message"), tool("b", "send_message", LONG.upper())]
    targets = sample_targets(tools, n=5)
    assert len(targets) == 1
    assert targets[0].relevant_tool_ids == ["a::send-message", "b::send_message"]


def test_per_server_cap_is_respected():
    tools = [tool("s", f"tool{i}", f"Does thing number {i} for the tester.") for i in range(10)]
    tools += [tool("t", f"other{i}", f"Does another thing number {i} here.") for i in range(2)]
    targets = sample_targets(tools, n=20, per_server_cap=3)
    servers = [target.tool.server for target in targets]
    assert servers.count("s") == 3
    assert servers.count("t") == 2


def test_sampling_is_deterministic_for_a_seed():
    tools = [tool(f"s{i}", "run", f"Runs job number {i} on the server.") for i in range(20)]
    first = [t.tool.tool_id for t in sample_targets(tools, n=5, seed=7)]
    second = [t.tool.tool_id for t in sample_targets(tools, n=5, seed=7)]
    assert first == second


def test_short_descriptions_are_excluded():
    tools = [tool("a", "tiny", "Short."), tool("b", "big")]
    assert [t.tool.name for t in sample_targets(tools, n=5)] == ["big"]


def test_returns_fewer_targets_when_the_catalog_is_small():
    tools = [tool(f"s{i}", "run", f"Runs job number {i} on the server.") for i in range(3)]
    assert len(sample_targets(tools, n=100)) == 3


def test_n_must_be_positive():
    with pytest.raises(ValueError):
        sample_targets([tool("a", "run")], n=0)
