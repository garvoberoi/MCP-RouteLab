"""Fake upstream servers shared by the gateway tests."""

from contextlib import asynccontextmanager

from mcp_routelab.gateway.core import Gateway
from mcp_routelab.gateway.upstream import CallResult, UpstreamTool
from mcp_routelab.retrieval.bm25 import BM25Retriever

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


def fake_opener(*upstreams, default_k=5):
    """A gateway opener for tests: builds a gateway over fake upstreams and starts it."""

    @asynccontextmanager
    async def opener():
        gateway = make_gateway(*upstreams, default_k=default_k)
        await gateway.start()
        yield gateway

    return opener
