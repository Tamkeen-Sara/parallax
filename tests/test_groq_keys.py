"""Groq client: free-tier keys rotate, rate-limited keys rest, rejected keys are dropped."""

import httpx
import pytest

from parallax.orchestrator import llm
from parallax.orchestrator.llm import GroqClient, KeyPool, LLMError, build_client

OK = {"choices": [{"message": {"content": "", "tool_calls": [{"function": {"name": "conclude", "arguments": "{\"verdict\": \"normal\"}"}}]}}], "model": "llama-3.3-70b-versatile", "usage": {"prompt_tokens": 10, "completion_tokens": 5}}


class FakeGroq:
    """Answers per key: a status code to return, or 200 with a tool call."""

    def __init__(self, status_by_key):
        self.status_by_key = status_by_key
        self.used = []

    def __call__(self, url, json, timeout, headers):
        key = headers["Authorization"].split()[-1]
        self.used.append(key)
        status = self.status_by_key.get(key, 200)
        req = httpx.Request("POST", url)
        if status == 200:
            return httpx.Response(200, json=OK, request=req)
        # The 401 body mentions limits too, so the status code, not the text, must decide.
        text = "rate limit reached" if status == 429 else "invalid key; daily limit info at console.groq.com"
        return httpx.Response(status, text=text, headers={"retry-after": "7"}, request=req)


@pytest.fixture
def keys(monkeypatch):
    for name in ("GROQ_API_KEY", "GROQ_API_KEYS", "GROQ_API_KEY_1", "GROQ_API_KEY_2"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("GROQ_API_KEYS", "k1, k2")
    monkeypatch.setenv("GROQ_API_KEY_1", "k3")


def test_keys_come_from_the_list_and_numbered_variables(keys):
    assert KeyPool("GROQ_API_KEY").keys == ["k1", "k2", "k3"]


def test_requests_rotate_through_the_keys(keys, monkeypatch):
    fake = FakeGroq({})
    monkeypatch.setattr(llm.httpx, "post", fake)
    c = build_client("groq", "llama-3.3-70b-versatile", None, "GROQ_API_KEY")
    assert isinstance(c, GroqClient) and c.url == "https://api.groq.com/openai/v1/chat/completions"
    for _ in range(4):
        r = c.complete("system", "user", [])
    assert fake.used == ["k1", "k2", "k3", "k1"]
    assert r.calls[0].name == "conclude"


def test_rate_limited_key_rests_and_the_next_key_answers(keys, monkeypatch):
    fake = FakeGroq({"k1": 429})
    monkeypatch.setattr(llm.httpx, "post", fake)
    c = GroqClient("llama-3.3-70b-versatile")
    c.complete("system", "user", [])
    assert fake.used == ["k1", "k2"]
    assert c.pool.rest_until[0] > c.pool.rest_until[1]
    c.complete("system", "user", [])
    c.complete("system", "user", [])
    assert "k1" not in fake.used[2:]


def test_rejected_key_is_dropped_and_all_down_raises(keys, monkeypatch):
    fake = FakeGroq({"k1": 401, "k2": 429, "k3": 429})
    monkeypatch.setattr(llm.httpx, "post", fake)
    c = GroqClient("llama-3.3-70b-versatile")
    c.max_wait_s = 0.0
    with pytest.raises(LLMError, match="all 3 Groq keys"):
        c.complete("system", "user", [])
    assert c.pool.dead == [True, False, False]


def test_waits_for_a_rate_limited_key_to_recover(keys, monkeypatch):
    calls = {"n": 0}

    def flaky(url, json, timeout, headers):
        calls["n"] += 1
        req = httpx.Request("POST", url)
        if calls["n"] <= 3:  # every key is throttled once, for a fraction of a second
            return httpx.Response(429, text="rate limit reached", headers={"retry-after": "0.2"}, request=req)
        return httpx.Response(200, json=OK, request=req)

    monkeypatch.setattr(llm.httpx, "post", flaky)
    c = GroqClient("openai/gpt-oss-120b")
    r = c.complete("system", "user", [])
    assert r.calls[0].name == "conclude" and calls["n"] == 4


def test_restricted_organisation_key_is_dropped(keys, monkeypatch):
    def restricted(url, json, timeout, headers):
        req = httpx.Request("POST", url)
        if headers["Authorization"].endswith("k1"):
            return httpx.Response(400, text='{"error":{"message":"Organization has been restricted."}}', request=req)
        return httpx.Response(200, json=OK, request=req)

    monkeypatch.setattr(llm.httpx, "post", restricted)
    c = GroqClient("openai/gpt-oss-120b")
    c.complete("system", "user", [])
    assert c.pool.dead[0] is True


def test_missing_keys_explain_how_to_set_them(monkeypatch):
    for name in ("GROQ_API_KEY", "GROQ_API_KEYS", "GROQ_API_KEY_1"):
        monkeypatch.delenv(name, raising=False)
    with pytest.raises(LLMError, match="GROQ_API_KEYS"):
        GroqClient("llama-3.3-70b-versatile")
