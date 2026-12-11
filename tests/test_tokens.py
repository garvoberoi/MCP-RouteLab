import json

import pytest

from mcp_routelab.evaluation.tokens import (
    estimate_tokens,
    format_token_report,
    render_tool,
    token_report,
)
from mcp_routelab.models import ToolRecord


def make_tool(name="run", description="Runs a job.", parameters=None) -> ToolRecord:
    return ToolRecord(
        tool_id=f"s::{name}",
        server="s",
        name=name,
        description=description,
        parameters=parameters or {},
    )


def test_render_includes_name_description_and_parameters():
    payload = json.loads(render_tool(make_tool(parameters={"url": "(string) The URL."})))
    assert payload == {
        "name": "run",
        "description": "Runs a job.",
        "parameters": {"url": "(string) The URL."},
    }


def test_render_omits_parameters_when_there_are_none():
    assert "parameters" not in json.loads(render_tool(make_tool()))


def test_estimate_rounds_up():
    assert estimate_tokens("") == 0
    assert estimate_tokens("abcd") == 1
    assert estimate_tokens("abcde") == 2


def test_report_totals_and_shortlist_costs():
    tools = [make_tool(name=f"tool{i}") for i in range(10)]
    report = token_report(tools, ks=(1, 5))
    assert report.n_tools == 10
    assert report.total_tokens == sum(estimate_tokens(render_tool(t)) for t in tools)
    assert report.shortlist_tokens[5] == pytest.approx(5 * report.mean_tokens_per_tool)
    assert report.saved_fraction(5) == pytest.approx(0.5)
    assert report.saved_fraction(1) == pytest.approx(0.9)


def test_empty_catalog_is_rejected():
    with pytest.raises(ValueError):
        token_report([])


def test_formatted_report_mentions_the_estimate_caveat():
    text = format_token_report(token_report([make_tool()]))
    assert "top 5" in text
    assert "~4 characters per token" in text
