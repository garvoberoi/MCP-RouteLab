"""A small real MCP server, launched as a subprocess by the stdio integration test."""

from mcp.server import MCPServer

mcp = MCPServer("demo-upstream")


@mcp.tool()
def add(a: int, b: int) -> int:
    """Add two numbers together."""
    return a + b


@mcp.tool()
def shout(text: str) -> str:
    """Convert text to upper case."""
    return text.upper()


@mcp.tool()
def reverse_text(text: str) -> str:
    """Reverse the characters of a text."""
    return text[::-1]


@mcp.tool()
def count_words(text: str) -> int:
    """Count the words in a text."""
    return len(text.split())


if __name__ == "__main__":
    mcp.run()
