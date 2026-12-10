from mcp_routelab.evaluation.generation import (
    GeneratedQuery,
    LlmQueryGenerator,
    build_prompt,
    leaks_tool_name,
)
from mcp_routelab.models import ToolRecord


class FakeClient:
    """Returns a fixed reply and records what it was asked."""

    def __init__(self, reply):
        self.reply = reply
        self.prompts = []
        self.schemas = []

    def generate(self, prompt, schema):
        self.prompts.append(prompt)
        self.schemas.append(schema)
        return self.reply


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


def test_generator_returns_a_stripped_query_and_sends_the_prompt():
    client = FakeClient(GeneratedQuery(query="  grab the table off this site  "))
    result = LlmQueryGenerator(client).generate(make_tool(), "casual")
    assert result == "grab the table off this site"
    assert "extract-web-data" in client.prompts[0]
    assert client.schemas == [GeneratedQuery]
