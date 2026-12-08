import sys

import pytest

from mcp_routelab.errors import MissingDependencyError
from mcp_routelab.evaluation.generation import (
    GeminiQueryGenerator,
    _is_retryable,
    build_prompt,
    leaks_tool_name,
)
from mcp_routelab.models import ToolRecord


def make_tool(name="extract-web-data") -> ToolRecord:
    return ToolRecord(
        tool_id=f"web::{name}",
        server="web",
        name=name,
        description="Extracts structured data from a web page.",
        parameters={"url": "(string) The page URL."},
    )


def test_prompt_contains_tool_details_and_style():
    prompt = build_prompt(make_tool(), "casual")
    assert "extract-web-data" in prompt
    assert "Extracts structured data" in prompt
    assert "relaxed, conversational" in prompt
    assert "<tool>" in prompt and "</tool>" in prompt


def test_prompt_can_ask_to_avoid_a_phrase():
    prompt = build_prompt(make_tool(), "vague", avoid="extract web data")
    assert 'contained "extract web data"' in prompt


def test_detects_a_copied_multiword_tool_name():
    assert leaks_tool_name("please extract web data from this page", make_tool())


def test_paraphrase_is_not_a_leak():
    assert not leaks_tool_name("pull the table out of this site for me", make_tool())


def test_single_word_names_are_never_leaks():
    assert not leaks_tool_name("read it", make_tool("read"))


def test_only_transient_http_codes_are_retryable():
    class Err(Exception):
        def __init__(self, code):
            self.code = code

    assert _is_retryable(Err(503)) and _is_retryable(Err(429))
    assert not _is_retryable(Err(404))
    assert not _is_retryable(ValueError("no code"))


def test_missing_dependency_gives_a_helpful_error(monkeypatch):
    monkeypatch.setitem(sys.modules, "google.genai", None)
    with pytest.raises(MissingDependencyError, match="datagen"):
        GeminiQueryGenerator(api_key="x", model="m")
