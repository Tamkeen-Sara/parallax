"""The local model client stops retrying a server that refused a connection, for a cooldown."""

import httpx
import pytest

from parallax.orchestrator import llm
from parallax.orchestrator.llm import LLMError, OpenAICompatClient


def test_refused_connection_is_not_retried_during_cooldown(monkeypatch):
    calls = []

    def refuse(url, **kwargs):
        calls.append(url)
        raise httpx.ConnectError("connection refused")

    monkeypatch.setattr(llm.httpx, "post", refuse)
    client = OpenAICompatClient("qwen3:8b", "http://localhost:11434/v1")
    with pytest.raises(LLMError, match="cannot reach"):
        client.complete("system", "user", [])
    with pytest.raises(LLMError, match="refused a connection recently"):
        client.complete("system", "user", [])
    assert len(calls) == 1

    client._down_until = 0.0
    with pytest.raises(LLMError, match="cannot reach"):
        client.complete("system", "user", [])
    assert len(calls) == 2


def test_timeouts_do_not_open_the_cooldown(monkeypatch):
    def slow(url, **kwargs):
        raise httpx.ReadTimeout("slow model")

    monkeypatch.setattr(llm.httpx, "post", slow)
    client = OpenAICompatClient("qwen3:8b", "http://localhost:11434/v1")
    for _ in range(2):
        with pytest.raises(LLMError, match="cannot reach"):
            client.complete("system", "user", [])
    assert client._down_until == 0.0
