import pytest

from mcp_routelab.models import ToolRecord


@pytest.fixture
def sample_tools() -> list[ToolRecord]:
    rows = [
        ("files", "read_file", "Reads the contents of a file from disk."),
        ("web", "extract-web-data", "Extracts structured data from a web page URL."),
        ("db", "run-sql-query", "Runs a SQL query against a database."),
        ("mail", "send-email", "Sends an email message to a recipient."),
        ("cal", "create-event", "Creates a calendar event with attendees."),
    ]
    return [
        ToolRecord(tool_id=f"{server}::{name}", server=server, name=name, description=desc)
        for server, name, desc in rows
    ]


@pytest.fixture
def anyio_backend():
    return "asyncio"
