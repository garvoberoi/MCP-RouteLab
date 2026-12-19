"""Exception types raised on purpose by mcp-routelab."""


class RoutelabError(Exception):
    """Base class for every error this package raises deliberately."""


class CatalogError(RoutelabError):
    """The tool catalog is missing, unreadable or malformed."""


class MissingDependencyError(RoutelabError):
    """An optional dependency needed for the requested feature is not installed."""


class DatasetError(RoutelabError):
    """An evaluation dataset file is missing or malformed."""


class GenerationError(RoutelabError):
    """The question generator failed to produce a usable result."""


class UnknownToolError(RoutelabError):
    """A call referred to a tool id the gateway does not know."""


class GatewayNotReadyError(RoutelabError):
    """The gateway was used before start() indexed its upstream tools, or no tools were found."""


class ConfigError(RoutelabError):
    """A configuration file is missing or invalid."""
