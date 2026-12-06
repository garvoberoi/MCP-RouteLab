import json

from mcp_routelab.config import Settings
from mcp_routelab.logging_conf import configure_logging, get_logger


def test_logs_go_to_stderr_not_stdout(capsys):
    configure_logging(Settings(_env_file=None))
    get_logger("test").info("hello")
    captured = capsys.readouterr()
    assert "hello" in captured.err
    assert captured.out == ""


def test_json_format_produces_valid_json(capsys):
    configure_logging(Settings(_env_file=None, log_format="json"))
    get_logger("test").warning("careful")
    record = json.loads(capsys.readouterr().err.strip())
    assert record["level"] == "WARNING"
    assert record["message"] == "careful"
    assert record["logger"] == "mcp_routelab.test"


def test_configuring_twice_does_not_duplicate_output(capsys):
    settings = Settings(_env_file=None)
    configure_logging(settings)
    configure_logging(settings)
    get_logger("test").info("once")
    assert capsys.readouterr().err.count("once") == 1
