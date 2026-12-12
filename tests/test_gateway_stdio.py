import sys
from pathlib import Path

import pytest

from mcp_routelab.gateway.stdio import UpstreamSpec, open_gateway
from mcp_routelab.retrieval.bm25 import BM25Retriever

pytestmark = pytest.mark.anyio

SERVER = Path(__file__).with_name("upstream_server.py")
DEMO = UpstreamSpec(name="demo", command=sys.executable, args=(str(SERVER),))


def factory(tools):
    return BM25Retriever(tools)


async def test_lists_searches_and_calls_a_real_stdio_server():
    async with open_gateway([DEMO], factory) as gateway:
        assert gateway.tool_count == 4

        best = gateway.search("add two numbers", k=1)[0]
        assert best.tool_id == "demo::add"
        assert "a" in best.input_schema["properties"]

        result = await gateway.call("demo::add", {"a": 2, "b": 3})
        assert not result.is_error
        assert result.text == "5"


async def test_a_server_that_cannot_start_is_skipped():
    broken = UpstreamSpec(name="broken", command="this-command-does-not-exist-12345")
    async with open_gateway([broken, DEMO], factory) as gateway:
        assert gateway.tool_count == 4
        assert "broken" in gateway.failed_upstreams


async def test_a_bad_call_comes_back_as_an_error_result():
    async with open_gateway([DEMO], factory) as gateway:
        result = await gateway.call("demo::add", {"a": "not a number", "b": 1})
        assert result.is_error
