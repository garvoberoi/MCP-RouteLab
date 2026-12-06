"""Load the MCP-tools dataset into ToolRecord objects, dropping the heavy embeddings."""

import json
from collections import Counter
from pathlib import Path

from mcp_routelab.errors import CatalogError
from mcp_routelab.logging_conf import get_logger
from mcp_routelab.models import ToolRecord

logger = get_logger("catalog")


def load_mcp_tools_dataset(path: Path) -> list[ToolRecord]:
    """Read the MCP-tools JSON file and return one ToolRecord per usable tool."""
    if not path.is_file():
        raise CatalogError(f"Catalog file not found: {path}")
    try:
        servers = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise CatalogError(f"Catalog file is not valid JSON: {path}") from exc
    if not isinstance(servers, list):
        raise CatalogError("Expected the catalog to be a list of servers")

    records: list[ToolRecord] = []
    seen: Counter = Counter()
    skipped = 0

    for server in servers:
        server_name = server.get("name") or "unknown"
        for tool in server.get("tools") or []:
            name, description = tool.get("name"), tool.get("description")
            if not name or not description:
                skipped += 1
                continue

            base_id = f"{server_name}::{name}"
            seen[base_id] += 1
            tool_id = base_id if seen[base_id] == 1 else f"{base_id}#{seen[base_id]}"

            raw_parameters = tool.get("parameter")
            parameters = (
                {str(k): str(v) for k, v in raw_parameters.items()}
                if isinstance(raw_parameters, dict)
                else {}
            )
            records.append(
                ToolRecord(
                    tool_id=tool_id,
                    server=server_name,
                    name=name,
                    description=description,
                    parameters=parameters,
                )
            )

    logger.info("Loaded %d tools from %d servers (%d skipped)", len(records), len(servers), skipped)
    return records
