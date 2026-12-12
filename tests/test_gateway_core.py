import pytest
from fakes import QUERY, mail_upstream, make_gateway, web_upstream

from mcp_routelab.errors import GatewayNotReadyError, UnknownToolError
from mcp_routelab.gateway.core import Gateway, parameters_from_schema
from mcp_routelab.gateway.upstream import CallResult
from mcp_routelab.retrieval.bm25 import BM25Retriever

pytestmark = pytest.mark.anyio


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
