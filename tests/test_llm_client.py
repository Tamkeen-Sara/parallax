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


def _reply(content, tool_calls=None):
    msg = {"role": "assistant", "content": content, **({"tool_calls": tool_calls} if tool_calls else {})}
    return httpx.Response(200, json={"model": "Qwen/Qwen3-8B", "choices": [{"message": msg}], "usage": {"prompt_tokens": 5, "completion_tokens": 7}})


def test_a_thinking_model_is_asked_with_auto_tool_choice_and_room_to_think(monkeypatch):
    sent = {}

    def post(url, json=None, **kwargs):
        sent.update(json)
        return _reply("<think>Check the event first.</think>", [{"function": {"name": "get_event", "arguments": '{"event_id": "ev-1"}'}}])

    monkeypatch.setattr(llm.httpx, "post", post)
    resp = OpenAICompatClient("Qwen/Qwen3-8B", "http://127.0.0.1:8001/v1").complete("s", "u", [{"name": "get_event"}])
    assert sent["tool_choice"] == "auto" and sent["max_tokens"] >= 4096
    assert [(c.name, c.arguments) for c in resp.calls] == [("get_event", {"event_id": "ev-1"})]
    assert resp.text == "", "the thinking is not kept as the reply"


def test_tool_calls_written_in_the_text_are_read(monkeypatch):
    text = '<think>two tools</think>\n<tool_call>\n{"name": "get_event", "arguments": {"event_id": "ev-1"}}\n</tool_call>\n<tool_call>{"name": "m2_who_is_it", "arguments": {"tracklet_id": "t1"}}</tool_call>'
    monkeypatch.setattr(llm.httpx, "post", lambda url, **kw: _reply(text))
    resp = OpenAICompatClient("qwen3:8b", "http://localhost:11434/v1").complete("s", "u", [])
    assert [c.name for c in resp.calls] == ["get_event", "m2_who_is_it"] and resp.calls[1].arguments == {"tracklet_id": "t1"}
