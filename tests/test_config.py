import pytest
from pydantic import ValidationError

from mcp_routelab.config import Settings


def test_defaults():
    settings = Settings(_env_file=None)
    assert settings.log_level == "INFO"
    assert settings.default_top_k == 5


def test_environment_overrides_defaults(monkeypatch):
    monkeypatch.setenv("ROUTELAB_LOG_LEVEL", "DEBUG")
    monkeypatch.setenv("ROUTELAB_DEFAULT_TOP_K", "10")
    settings = Settings(_env_file=None)
    assert settings.log_level == "DEBUG"
    assert settings.default_top_k == 10


def test_invalid_values_are_rejected(monkeypatch):
    monkeypatch.setenv("ROUTELAB_LOG_LEVEL", "LOUD")
    with pytest.raises(ValidationError):
        Settings(_env_file=None)
