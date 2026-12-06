from mcp_routelab.models import ToolRecord


def make_tool(**overrides) -> ToolRecord:
    fields = {
        "tool_id": "web::extract-web-data",
        "server": "web",
        "name": "extract-web-data",
        "description": "Extracts data from a URL.",
        "parameters": {"url": "(string) The URL."},
    }
    return ToolRecord(**{**fields, **overrides})


def test_search_text_splits_hyphenated_names():
    text = make_tool().search_text
    assert "extract web data" in text
    assert "extract-web-data" not in text


def test_search_text_includes_server_and_parameter_names():
    text = make_tool().search_text
    assert text.startswith("web ")
    assert text.endswith("url")
