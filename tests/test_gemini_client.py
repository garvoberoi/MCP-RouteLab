import sys

import pytest

from mcp_routelab.errors import MissingDependencyError
from mcp_routelab.evaluation.gemini_client import GeminiJsonClient, is_retryable


class FakeApiError(Exception):
    def __init__(self, code):
        self.code = code


def test_only_transient_http_codes_are_retryable():
    assert is_retryable(FakeApiError(503)) and is_retryable(FakeApiError(429))
    assert not is_retryable(FakeApiError(404))
    assert not is_retryable(ValueError("no code"))


def test_missing_dependency_gives_a_helpful_error(monkeypatch):
    monkeypatch.setitem(sys.modules, "google.genai", None)
    with pytest.raises(MissingDependencyError, match="datagen"):
        GeminiJsonClient(api_key="x", model="m")
