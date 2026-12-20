"""Failover wrapper: provider errors fall through to the next candidate.

Run: cd ~/projects/resume-agent && .venv/bin/python -m pytest tests/test_llm_failover.py -q
"""
import pytest

from llm_failover import FailoverChat


class Boom:
    def __init__(self, msg="429 Too Many Requests"):
        self.msg = msg
        self.calls = 0

    def stream(self, messages):
        self.calls += 1
        raise RuntimeError(self.msg)

    def invoke(self, messages, **kwargs):
        self.calls += 1
        raise RuntimeError(self.msg)


class Good:
    def __init__(self, chunks=("Hel", "lo"), reply="hello"):
        self.chunks = chunks
        self.reply = reply
        self.calls = 0

    def stream(self, messages):
        self.calls += 1
        yield from self.chunks

    def invoke(self, messages, **kwargs):
        self.calls += 1
        return self.reply


class MidFail:
    """Yields one chunk, then blows up mid-answer."""

    def stream(self, messages):
        yield "partial"
        raise RuntimeError("connection dropped")

    def invoke(self, messages, **kwargs):
        raise RuntimeError("connection dropped")


def test_stream_falls_over_when_primary_raises_before_any_chunk():
    bad, good = Boom(), Good()
    chat = FailoverChat([("opencode", bad), ("openrouter", good)])

    out = "".join(chat.stream(["hi"]))

    assert out == "Hello"
    assert bad.calls == 1
    assert good.calls == 1


def test_stream_does_not_retry_after_partial_output():
    chat = FailoverChat([("opencode", MidFail()), ("openrouter", Good())])

    gen = chat.stream(["hi"])
    assert next(gen) == "partial"
    with pytest.raises(RuntimeError, match="connection dropped"):
        list(gen)


def test_invoke_falls_over_in_order():
    bad, good = Boom("401 Unauthorized"), Good()
    chat = FailoverChat([("opencode", bad), ("openrouter", good)])

    assert chat.invoke(["hi"]) == "hello"
    assert bad.calls == 1
    assert good.calls == 1


def test_all_providers_fail_raises_last_error():
    chat = FailoverChat([("a", Boom("first")), ("b", Boom("second"))])

    with pytest.raises(RuntimeError, match="second"):
        chat.invoke(["hi"])
