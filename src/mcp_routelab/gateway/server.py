"""The MCP server: two tools, search_tools and call_tool, in front of a Gateway."""

from collections.abc import AsyncIterator, Callable
from contextlib import AbstractAsyncContextManager, asynccontextmanager
from dataclasses import dataclass
from typing import Annotated, Any

from mcp.server import MCPServer
from mcp.server.mcpserver import Context
from mcp.server.mcpserver.exceptions import ToolError
from pydantic import BaseModel, Field

from mcp_routelab import __version__
from mcp_routelab.errors import RoutelabError
from mcp_routelab.gateway.core import Gateway, ShortlistItem

MAX_K = 20
NO_MATCH_HINT = "No tools matched. Try different words, or describe the task another way."
GatewayOpener = Callable[[], AbstractAsyncContextManager[Gateway]]


class SearchResponse(BaseModel):
    query: str
    tools: list[ShortlistItem]
    hint: str | None = Field(default=None, description="Advice, set when nothing matched.")


@dataclass
class AppContext:
    gateway: Gateway


def create_server(gateway_opener: GatewayOpener) -> MCPServer:
    """Build the MCP server. The gateway is opened when the server starts and closed on shutdown."""

    @asynccontextmanager
    async def lifespan(server: MCPServer) -> AsyncIterator[AppContext]:
        async with gateway_opener() as gateway:
            yield AppContext(gateway=gateway)

    mcp = MCPServer("mcp-routelab", version=__version__, lifespan=lifespan)

    @mcp.tool()
    def search_tools(
        query: Annotated[str, Field(description="What you want to do, in plain language.")],
        ctx: Context[AppContext],
        k: Annotated[int, Field(ge=1, le=MAX_K, description="How many tools to return.")]
        | None = None,
    ) -> SearchResponse:
        """Find tools for a task.

        Describe what you want to do in plain language. Returns the nearest-matching tools from
        every connected server, each with a tool_id, a description and an input schema. The
        results are only the closest matches and may not fit the task, so read each description
        before running one with call_tool.
        """
        gateway = ctx.request_context.lifespan_context.gateway
        tools = gateway.search(query, k)
        return SearchResponse(query=query, tools=tools, hint=None if tools else NO_MATCH_HINT)

    @mcp.tool(structured_output=False)
    async def call_tool(
        tool_id: Annotated[
            str, Field(description="A tool id exactly as returned by search_tools.")
        ],
        ctx: Context[AppContext],
        arguments: Annotated[
            dict[str, Any] | None, Field(description="Arguments matching the tool's input_schema.")
        ] = None,
    ) -> str:
        """Run a tool that search_tools returned.

        Pass its tool_id exactly as returned, and arguments matching its input schema.
        """
        gateway = ctx.request_context.lifespan_context.gateway
        try:
            result = await gateway.call(tool_id, arguments)
        except RoutelabError as exc:
            raise ToolError(str(exc)) from exc
        if result.is_error:
            raise ToolError(result.text)
        return result.text

    return mcp
