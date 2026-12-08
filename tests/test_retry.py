import pytest

from mcp_routelab.retry import call_with_retries


class Transient(Exception):
    code = 503


def test_succeeds_after_transient_failures():
    calls = []

    def flaky():
        calls.append(1)
        if len(calls) < 3:
            raise Transient("busy")
        return "ok"

    delays: list[float] = []
    result = call_with_retries(
        flaky, is_retryable=lambda e: True, base_delay=2.0, sleep=delays.append
    )
    assert result == "ok"
    assert delays == [2.0, 4.0]


def test_non_retryable_errors_are_raised_immediately():
    def boom():
        raise ValueError("bad input")

    with pytest.raises(ValueError):
        call_with_retries(boom, is_retryable=lambda e: False, sleep=lambda s: None)


def test_gives_up_after_max_attempts():
    calls = []

    def always_fails():
        calls.append(1)
        raise Transient("busy")

    with pytest.raises(Transient):
        call_with_retries(
            always_fails, is_retryable=lambda e: True, max_attempts=3, sleep=lambda s: None
        )
    assert len(calls) == 3
