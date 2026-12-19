"""Read the list of upstream servers from a JSON file in the common 'mcpServers' shape."""

import json
from pathlib import Path

from mcp_routelab.errors import ConfigError
from mcp_routelab.gateway.stdio import UpstreamSpec


def _spec_from_entry(name: str, entry: object) -> UpstreamSpec:
    if not isinstance(entry, dict):
        raise ConfigError(f"Upstream {name!r} must be an object")
    command = entry.get("command")
    if not isinstance(command, str) or not command:
        raise ConfigError(f"Upstream {name!r} needs a 'command' string")

    args = entry.get("args", [])
    if not isinstance(args, list) or not all(isinstance(a, str) for a in args):
        raise ConfigError(f"Upstream {name!r}: 'args' must be a list of strings")

    env = entry.get("env", {})
    if not isinstance(env, dict) or not all(
        isinstance(k, str) and isinstance(v, str) for k, v in env.items()
    ):
        raise ConfigError(f"Upstream {name!r}: 'env' must map strings to strings")

    return UpstreamSpec(name=name, command=command, args=tuple(args), env=dict(env))


def load_upstream_specs(path: Path) -> list[UpstreamSpec]:
    """Return one UpstreamSpec per entry under 'mcpServers'."""
    if not path.is_file():
        raise ConfigError(
            f"Upstream config not found: {path}. Copy routelab.example.json to routelab.json."
        )
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ConfigError(f"Upstream config is not valid JSON: {path}") from exc

    servers = raw.get("mcpServers") if isinstance(raw, dict) else None
    if not isinstance(servers, dict) or not servers:
        raise ConfigError(f"{path} must contain a non-empty 'mcpServers' object")
    return [_spec_from_entry(name, entry) for name, entry in servers.items()]
