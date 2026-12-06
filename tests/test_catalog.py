import json

import pytest

from mcp_routelab.catalog.loader import load_mcp_tools_dataset
from mcp_routelab.errors import CatalogError
from mcp_routelab.models import ToolRecord


def write_catalog(tmp_path, servers):
    path = tmp_path / "catalog.json"
    path.write_text(json.dumps(servers), encoding="utf-8")
    return path


def tool(name="read", description="Reads a file.", **extra):
    return {"name": name, "description": description, "description_embedding": [0.1], **extra}


def test_loads_tools_and_ignores_embeddings(tmp_path):
    path = write_catalog(
        tmp_path,
        [{"name": "files", "tools": [tool(parameter={"path": "(string) File path."})]}],
    )
    records = load_mcp_tools_dataset(path)

    assert [r.tool_id for r in records] == ["files::read"]
    assert records[0].parameters == {"path": "(string) File path."}
    assert not any("embedding" in field for field in ToolRecord.model_fields)


def test_duplicate_tool_ids_are_disambiguated(tmp_path):
    path = write_catalog(tmp_path, [{"name": "files", "tools": [tool(), tool()]}])
    ids = [r.tool_id for r in load_mcp_tools_dataset(path)]
    assert ids == ["files::read", "files::read#2"]


def test_tools_without_name_or_description_are_skipped(tmp_path):
    path = write_catalog(
        tmp_path,
        [{"name": "files", "tools": [tool(name=""), tool(description=""), tool(name="ok")]}],
    )
    assert [r.name for r in load_mcp_tools_dataset(path)] == ["ok"]


def test_missing_file_raises_catalog_error(tmp_path):
    with pytest.raises(CatalogError, match="not found"):
        load_mcp_tools_dataset(tmp_path / "nope.json")


def test_invalid_json_raises_catalog_error(tmp_path):
    path = tmp_path / "bad.json"
    path.write_text("{not json", encoding="utf-8")
    with pytest.raises(CatalogError, match="not valid JSON"):
        load_mcp_tools_dataset(path)
