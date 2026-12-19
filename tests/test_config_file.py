import json

import pytest

from mcp_routelab.errors import ConfigError
from mcp_routelab.gateway.config_file import load_upstream_specs


def write(tmp_path, payload):
    path = tmp_path / "routelab.json"
    path.write_text(payload if isinstance(payload, str) else json.dumps(payload), encoding="utf-8")
    return path


def test_loads_specs_with_defaults(tmp_path):
    path = write(
        tmp_path, {"mcpServers": {"time": {"command": "uvx", "args": ["mcp-server-time"]}}}
    )
    spec = load_upstream_specs(path)[0]
    assert (spec.name, spec.command, spec.args, spec.env) == (
        "time",
        "uvx",
        ("mcp-server-time",),
        {},
    )


def test_env_is_passed_through(tmp_path):
    path = write(tmp_path, {"mcpServers": {"a": {"command": "x", "env": {"KEY": "value"}}}})
    assert load_upstream_specs(path)[0].env == {"KEY": "value"}


def test_missing_file_points_to_the_example(tmp_path):
    with pytest.raises(ConfigError, match="example"):
        load_upstream_specs(tmp_path / "nope.json")


def test_invalid_json_is_reported(tmp_path):
    with pytest.raises(ConfigError, match="not valid JSON"):
        load_upstream_specs(write(tmp_path, "{oops"))


@pytest.mark.parametrize(
    "payload",
    [
        [],
        {},
        {"mcpServers": {}},
        {"mcpServers": {"a": "not an object"}},
        {"mcpServers": {"a": {}}},
        {"mcpServers": {"a": {"command": ""}}},
        {"mcpServers": {"a": {"command": "x", "args": "not a list"}}},
        {"mcpServers": {"a": {"command": "x", "args": [1]}}},
        {"mcpServers": {"a": {"command": "x", "env": {"K": 1}}}},
    ],
)
def test_invalid_shapes_are_rejected(tmp_path, payload):
    with pytest.raises(ConfigError):
        load_upstream_specs(write(tmp_path, payload))
