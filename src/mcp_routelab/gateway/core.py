"""Gateway core: index the tools of several upstream servers, shortlist them, route calls."""

from collections.abc import Callable, Sequence
from typing import Any

from pydantic import BaseModel

from mcp_routelab.errors import GatewayNotReadyError, UnknownToolError
from mcp_routelab.gateway.upstream import CallResult, Upstream, UpstreamTool
from mcp_routelab.logging_conf import get_logger
from mcp_routelab.models import ToolRecord
from mcp_routelab.retrieval.base import Retriever

logger = get_logger("gateway")

RetrieverFactory = Callable[[Sequence[ToolRecord]], Retriever]


class ShortlistItem(BaseModel):
    """One shortlisted tool, with what the assistant needs to call it."""

    tool_id: str
    description: str
    input_schema: dict[str, Any]
    score: float


def parameters_from_schema(schema: dict[str, Any]) -> dict[str, str]:
    """Flatten a JSON Schema's top-level properties into {name: '(type) description'}."""
    parameters: dict[str, str] = {}
    for name, spec in (schema.get("properties") or {}).items():
        spec = spec if isinstance(spec, dict) else {}
        kind = spec.get("type")
        parts = [f"({kind})" if isinstance(kind, str) else "", str(spec.get("description", ""))]
        parameters[str(name)] = " ".join(part for part in parts if part)
    return parameters


def to_record(server: str, tool: UpstreamTool) -> ToolRecord:
    return ToolRecord(
        tool_id=f"{server}::{tool.name}",
        server=server,
        name=tool.name,
        description=tool.description or "",
        parameters=parameters_from_schema(tool.input_schema),
        input_schema=tool.input_schema,
    )


class Gateway:
    def __init__(
        self,
        upstreams: Sequence[Upstream],
        retriever_factory: RetrieverFactory,
        default_k: int = 5,
    ) -> None:
        if not upstreams:
            raise ValueError("At least one upstream is required")
        names = [upstream.name for upstream in upstreams]
        if len(names) != len(set(names)):
            raise ValueError("Upstream names must be unique")
        if default_k < 1:
            raise ValueError("default_k must be at least 1")

        self._upstreams = list(upstreams)
        self._retriever_factory = retriever_factory
        self._default_k = default_k
        self._records: dict[str, ToolRecord] = {}
        self._owner: dict[str, tuple[Upstream, str]] = {}
        self._retriever: Retriever | None = None
        self.failed_upstreams: dict[str, str] = {}

    @property
    def tool_count(self) -> int:
        return len(self._records)

    async def start(self) -> None:
        """List every upstream's tools and build the search index."""
        for upstream in self._upstreams:
            try:
                tools = await upstream.list_tools()
            except Exception as exc:  # one broken server must not take the others down
                logger.warning("Upstream %s could not list its tools: %s", upstream.name, exc)
                self.failed_upstreams[upstream.name] = str(exc)
                continue
            for tool in tools:
                record = to_record(upstream.name, tool)
                if record.tool_id in self._records:
                    logger.warning("Ignoring duplicate tool %s", record.tool_id)
                    continue
                self._records[record.tool_id] = record
                self._owner[record.tool_id] = (upstream, tool.name)

        if not self._records:
            raise GatewayNotReadyError(
                f"No tools available from any upstream (failed: {sorted(self.failed_upstreams)})"
            )
        self._retriever = self._retriever_factory(list(self._records.values()))
        logger.info("Indexed %d tools from %d upstreams", len(self._records), len(self._upstreams))

    def search(self, query: str, k: int | None = None) -> list[ShortlistItem]:
        """Return the k best-matching tools for a natural-language request."""
        retriever = self._require_started()
        hits = retriever.search(query, k or self._default_k)
        return [
            ShortlistItem(
                tool_id=hit.tool_id,
                description=self._records[hit.tool_id].description,
                input_schema=self._records[hit.tool_id].input_schema or {},
                score=hit.score,
            )
            for hit in hits
        ]

    async def call(self, tool_id: str, arguments: dict[str, Any] | None = None) -> CallResult:
        """Forward a call to the upstream server that owns the tool."""
        self._require_started()
        owner = self._owner.get(tool_id)
        if owner is None:
            raise UnknownToolError(
                f"Unknown tool id {tool_id!r}. Use search_tools to find valid ids."
            )
        upstream, tool_name = owner
        try:
            return await upstream.call_tool(tool_name, arguments or {})
        except Exception as exc:
            logger.exception("Upstream %s failed on %s", upstream.name, tool_name)
            return CallResult(text=f"Upstream {upstream.name} failed: {exc}", is_error=True)

    def _require_started(self) -> Retriever:
        if self._retriever is None:
            raise GatewayNotReadyError("The gateway has not been started")
        return self._retriever
