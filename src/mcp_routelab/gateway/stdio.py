"""Real upstream servers: launch MCP servers as subprocesses and talk to them over stdio."""

from collections.abc import AsyncIterator, Sequence
from contextlib import AsyncExitStack, asynccontextmanager
from dataclasses import dataclass, field
from typing import Any

from mcp import Client, StdioServerParameters

from mcp_routelab.gateway.core import Gateway, RetrieverFactory
from mcp_routelab.gateway.upstream import CallResult, UpstreamTool
from mcp_routelab.logging_conf import get_logger

logger = get_logger("gateway.stdio")


@dataclass(frozen=True)
class UpstreamSpec:
    """How to launch one upstream server."""

    name: str
    command: str
    args: tuple[str, ...] = ()
    env: dict[str, str] = field(default_factory=dict)


class StdioUpstream:
    """An upstream MCP server running as a subprocess."""

    def __init__(self, spec: UpstreamSpec) -> None:
        self.name = spec.name
        self._params = StdioServerParameters(
            command=spec.command, args=list(spec.args), env=spec.env or None
        )
        self._client: Client | None = None
        self._connect_error: str | None = None

    async def connect(self, stack: AsyncExitStack) -> None:
        """Start the subprocess. A failure is remembered, so one bad upstream cannot stop the rest."""
        try:
            self._client = await stack.enter_async_context(Client(self._params))
        except Exception as exc:
            logger.warning("Could not start upstream %s: %s", self.name, exc)
            self._connect_error = str(exc)

    async def list_tools(self) -> list[UpstreamTool]:
        result = await self._require_client().list_tools()
        return [
            UpstreamTool(
                name=tool.name,
                description=tool.description or "",
                input_schema=dict(tool.input_schema or {}),
            )
            for tool in result.tools
        ]

    async def call_tool(self, name: str, arguments: dict[str, Any]) -> CallResult:
        result = await self._require_client().call_tool(name, arguments)
        parts = [block.text for block in result.content if getattr(block, "type", "") == "text"]
        text = "\n".join(parts) if parts else "(the tool returned no text content)"
        return CallResult(text=text, is_error=bool(result.is_error))

    def _require_client(self) -> Client:
        if self._client is None:
            raise RuntimeError(f"upstream {self.name!r} is not connected: {self._connect_error}")
        return self._client


@asynccontextmanager
async def open_gateway(
    specs: Sequence[UpstreamSpec], retriever_factory: RetrieverFactory, default_k: int = 5
) -> AsyncIterator[Gateway]:
    """Launch every upstream, start a gateway over them, and shut everything down on exit."""
    async with AsyncExitStack() as stack:
        upstreams = []
        for spec in specs:
            upstream = StdioUpstream(spec)
            await upstream.connect(stack)
            upstreams.append(upstream)

        gateway = Gateway(upstreams, retriever_factory, default_k)
        await gateway.start()
        yield gateway
