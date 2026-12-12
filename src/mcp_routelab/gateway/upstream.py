"""What the gateway needs from a downstream MCP server, written as a small protocol."""

from dataclasses import dataclass, field
from typing import Any, Protocol


@dataclass(frozen=True)
class UpstreamTool:
    name: str
    description: str
    input_schema: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class CallResult:
    text: str
    is_error: bool = False


class Upstream(Protocol):
    """A downstream server the gateway can list tools from and call tools on."""

    name: str

    async def list_tools(self) -> list[UpstreamTool]: ...

    async def call_tool(self, name: str, arguments: dict[str, Any]) -> CallResult: ...
