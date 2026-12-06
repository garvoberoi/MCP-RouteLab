"""Logging setup. Logs go to stderr, because stdout carries the MCP protocol on stdio."""

import json
import logging
import sys
from datetime import datetime, timezone

from mcp_routelab.config import Settings

LOGGER_NAME = "mcp_routelab"


class JsonFormatter(logging.Formatter):
    """One JSON object per line, for log aggregation systems."""

    def format(self, record: logging.LogRecord) -> str:
        payload = {
            "time": datetime.fromtimestamp(record.created, tz=timezone.utc).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)
        return json.dumps(payload)


def configure_logging(settings: Settings) -> None:
    """Configure the package logger. Safe to call more than once."""
    logger = logging.getLogger(LOGGER_NAME)
    logger.setLevel(settings.log_level)
    logger.propagate = False

    handler = logging.StreamHandler(sys.stderr)
    if settings.log_format == "json":
        handler.setFormatter(JsonFormatter())
    else:
        handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)-8s %(name)s: %(message)s"))

    logger.handlers.clear()
    logger.addHandler(handler)


def get_logger(name: str) -> logging.Logger:
    """Return a child logger, e.g. get_logger("gateway") -> mcp_routelab.gateway."""
    return logging.getLogger(f"{LOGGER_NAME}.{name}")
