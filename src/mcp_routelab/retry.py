"""Retry with exponential backoff for calls to flaky external services."""

import time
from collections.abc import Callable
from typing import TypeVar

from mcp_routelab.logging_conf import get_logger

T = TypeVar("T")
logger = get_logger("retry")


def call_with_retries(
    func: Callable[[], T],
    *,
    is_retryable: Callable[[Exception], bool],
    max_attempts: int = 4,
    base_delay: float = 2.0,
    sleep: Callable[[float], None] = time.sleep,
) -> T:
    """Call func, retrying retryable errors with delays of 2s, 4s, 8s..."""
    for attempt in range(1, max_attempts + 1):
        try:
            return func()
        except Exception as exc:
            if attempt == max_attempts or not is_retryable(exc):
                raise
            delay = base_delay * 2 ** (attempt - 1)
            logger.warning("Attempt %d failed (%s); retrying in %.0fs", attempt, exc, delay)
            sleep(delay)
    raise AssertionError("unreachable")
