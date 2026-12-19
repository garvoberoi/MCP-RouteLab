import json
import sys
from pathlib import Path

import pytest
from mcp import Client, StdioServerParameters

from mcp_routelab.cli import build_parser

pytestmark = pytest.mark.anyio

UPSTREAM = Path(__file__).with_name("upstream_server.py")


def test_serve_parses_its_options():
    parser = build_parser()
    assert parser.parse_args(["serve"]).config is None
    assert parser.parse_args(["serve", "--config", "x.json"]).config == Path("x.json")


async def test_the_served_gateway_works_through_real_stdio(tmp_path):
    config = tmp_path / "routelab.json"
    entry = {"command": sys.executable, "args": [str(UPSTREAM)]}
    config.write_text(json.dumps({"mcpServers": {"demo": entry}}), encoding="utf-8")

    server = StdioServerParameters(
        command=sys.executable,
        args=["-m", "mcp_routelab", "serve"],
        env={"ROUTELAB_UPSTREAMS_FILE": str(config), "ROUTELAB_RETRIEVER": "bm25"},
    )
    async with Client(server) as client:
        tools = (await client.list_tools()).tools
        assert sorted(tool.name for tool in tools) == ["call_tool", "search_tools"]

        found = await client.call_tool("search_tools", {"query": "add two numbers", "k": 1})
        assert found.structured_content["tools"][0]["tool_id"] == "demo::add"

        result = await client.call_tool(
            "call_tool", {"tool_id": "demo::add", "arguments": {"a": 2, "b": 3}}
        )
        assert not result.is_error
        assert result.content[0].text == "5"
