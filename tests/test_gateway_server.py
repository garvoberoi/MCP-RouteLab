import pytest
from fakes import QUERY, mail_upstream, make_gateway, web_upstream
from mcp import Client

from mcp_routelab.gateway.server import create_server

pytestmark = pytest.mark.anyio


@pytest.fixture
async def client():
    mcp = create_server(lambda: make_gateway(web_upstream(), mail_upstream(fail_calls=False)))
    async with Client(mcp, raise_exceptions=True) as connected:
        yield connected


async def test_exposes_exactly_two_tools(client):
    tools = (await client.list_tools()).tools
    assert sorted(tool.name for tool in tools) == ["call_tool", "search_tools"]


async def test_search_tools_returns_a_shortlist_with_schemas(client):
    result = await client.call_tool("search_tools", {"query": QUERY, "k": 2})
    shortlist = result.structured_content["tools"]
    assert {item["tool_id"] for item in shortlist} == {"web::fetch-page", "mail::send-email"}
    fetch = next(item for item in shortlist if item["tool_id"] == "web::fetch-page")
    assert "url" in fetch["input_schema"]["properties"]
    assert result.structured_content["hint"] is None


async def test_search_with_no_match_returns_a_hint(client):
    result = await client.call_tool("search_tools", {"query": "quantum entanglement"})
    assert result.structured_content["tools"] == []
    assert result.structured_content["hint"]


async def test_search_rejects_an_out_of_range_k(client):
    result = await client.call_tool("search_tools", {"query": QUERY, "k": 0})
    assert result.is_error


async def test_call_tool_forwards_to_the_upstream(client):
    result = await client.call_tool(
        "call_tool", {"tool_id": "mail::send-email", "arguments": {"to": "a@b.c"}}
    )
    assert not result.is_error
    assert result.content[0].text == "send-email done"


async def test_unknown_tool_id_is_an_error_the_model_can_read(client):
    result = await client.call_tool("call_tool", {"tool_id": "nope::missing"})
    assert result.is_error
    assert "search_tools" in result.content[0].text


async def test_upstream_failure_is_an_error_result_not_a_crash():
    mcp = create_server(lambda: make_gateway(mail_upstream(fail_calls=True)))
    async with Client(mcp, raise_exceptions=True) as connected:
        result = await connected.call_tool("call_tool", {"tool_id": "mail::send-email"})
    assert result.is_error
    assert "failed" in result.content[0].text
