"""Exception types raised on purpose by mcp-routelab."""


class RoutelabError(Exception):
    """Base class for every error this package raises deliberately."""


class CatalogError(RoutelabError):
    """The tool catalog is missing, unreadable or malformed."""
