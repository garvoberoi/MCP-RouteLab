import pytest

from mcp_routelab.errors import GatewayNotReadyError, UnknownToolError
from mcp_routelab.gateway.core import Gateway, parameters_from_schema
from mcp_routelab.gateway.upstream import CallResult, UpstreamTool
from mcp_routelab.retrieval.bm25 import BM25Retriever

pytestmark = pytest.mark.anyio

QUERY = "send an email or fetch a page"


class FakeUpstream:
    def __init__(self, name, tools, fail_listing=False, fail_calls=False):
        self.name = name
        self.tools = tools
        self.fail_listing = fail_listing
        self.fail_calls = fail_calls
        self.calls = []

    async def list_tools(self):
        if self.fail_listing:
            raise RuntimeError("server is down")
        return self.tools

    async def call_tool(self, name, arguments):
        if self.fail_calls:
            raise RuntimeError("crashed")
        self.calls.append((name, arguments))
        return CallResult(text=f"{name} done")


def fillers(prefix):
    """Unrelated tools, so the BM25 corpus is big enough for word weights to be meaningful."""
    return [
        UpstreamTool(f"{prefix}-archive-{i}", f"Archives record number {i} in the vault.")
        for i in range(3)
    ]


def web_upstream(**kwargs):
    schema = {"properties": {"url": {"type": "string", "description": "Page to read."}}}
    tools = [UpstreamTool("fetch-page", "Fetches a web page and returns its text.", schema)]
    return FakeUpstream("web", tools + fillers("web"), **kwargs)


def mail_upstream(**kwargs):
    tools = [UpstreamTool("send-email", "Sends an email message to a recipient.")]
    return FakeUpstream("mail", tools + fillers("mail"), **kwargs)


def make_gateway(*upstreams, default_k=5):
    return Gateway(list(upstreams), lambda tools: BM25Retriever(tools), default_k)


async def test_indexes_the_tools_of_every_upstream_with_namespaced_ids():
    gateway = make_gateway(web_upstream(), mail_upstream())
    await gateway.start()
    assert gateway.tool_count == 8
    ids = {item.tool_id for item in gateway.search(QUERY, k=5)}
    assert ids == {"web::fetch-page", "mail::send-email"}


async def test_search_returns_the_best_match_with_its_schema():
    gateway = make_gateway(web_upstream(), mail_upstream())
    await gateway.start()
    best = gateway.search("read a web page", k=1)[0]
    assert best.tool_id == "web::fetch-page"
    assert "url" in best.input_schema["properties"]


async def test_default_k_is_used_when_none_is_given():
    gateway = make_gateway(web_upstream(), mail_upstream(), default_k=1)
    await gateway.start()
    assert len(gateway.search(QUERY)) == 1


async def test_call_goes_to_the_owning_upstream_with_the_original_tool_name():
    mail = mail_upstream()
    gateway = make_gateway(web_upstream(), mail)
    await gateway.start()
    result = await gateway.call("mail::send-email", {"to": "a@b.c"})
    assert result == CallResult(text="send-email done")
    assert mail.calls == [("send-email", {"to": "a@b.c"})]


async def test_unknown_tool_id_is_rejected_with_guidance():
    gateway = make_gateway(web_upstream())
    await gateway.start()
    with pytest.raises(UnknownToolError, match="search_tools"):
        await gateway.call("nope::missing")


async def test_using_the_gateway_before_start_is_an_error():
    gateway = make_gateway(web_upstream())
    with pytest.raises(GatewayNotReadyError):
        gateway.search("anything")
    with pytest.raises(GatewayNotReadyError):
        await gateway.call("web::fetch-page")


async def test_a_failing_upstream_is_skipped_and_recorded():
    gateway = make_gateway(web_upstream(fail_listing=True), mail_upstream())
    await gateway.start()
    assert gateway.tool_count == 4
    assert "web" in gateway.failed_upstreams


async def test_start_fails_when_no_upstream_provides_tools():
    gateway = make_gateway(web_upstream(fail_listing=True))
    with pytest.raises(GatewayNotReadyError, match="No tools"):
        await gateway.start()


async def test_an_upstream_crash_during_a_call_becomes_an_error_result():
    gateway = make_gateway(mail_upstream(fail_calls=True))
    await gateway.start()
    result = await gateway.call("mail::send-email")
    assert result.is_error
    assert "mail failed" in result.text


def test_constructor_rejects_bad_arguments():
    with pytest.raises(ValueError):
        Gateway([], lambda tools: BM25Retriever(tools))
    with pytest.raises(ValueError, match="unique"):
        make_gateway(mail_upstream(), mail_upstream())
    with pytest.raises(ValueError):
        make_gateway(mail_upstream(), default_k=0)


def test_schema_properties_become_type_and_description_text():
    schema = {
        "properties": {
            "url": {"type": "string", "description": "Page to read."},
            "depth": {"type": ["integer", "null"]},
            "raw": "not a dict",
        }
    }
    assert parameters_from_schema(schema) == {
        "url": "(string) Page to read.",
        "depth": "",
        "raw": "",
    }
    assert parameters_from_schema({}) == {}
