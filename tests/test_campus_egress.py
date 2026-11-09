"""Campus data never leaves the lab: hosted model APIs are refused and no outbound call is made."""

from __future__ import annotations

import httpx
import pytest

from parallax.core.config import Settings
from parallax.core.context import Context
from parallax.modules.base import ToolSpec
from parallax.orchestrator.agent import Orchestrator
from parallax.orchestrator.llm import EgressRefused, ScriptedPlanner, build_client, check_egress, is_lab_url


def campus_ctx(tmp_path, **agent):
    s = Settings(data_class="campus")
    s.store.url = f"sqlite:///{tmp_path}/p.db"
    s.store.evidence_dir = str(tmp_path / "ev")
    s.store.eventlog_path = str(tmp_path / "log.jsonl")
    s.store.artifacts_dir = str(tmp_path / "art")
    for k, v in agent.items():
        setattr(s.agent, k, v)
    return Context.from_settings(s)


def test_default_site_is_campus():
    assert Settings().data_class == "campus"


@pytest.mark.parametrize("url,expected", [
    ("http://localhost:11434/v1", True),
    ("http://127.0.0.1:8000/v1", True),
    ("http://10.3.4.5:8000/v1", True),
    ("http://192.168.1.20/v1", True),
    ("http://workstation.lan/v1", True),
    ("https://api.anthropic.com", False),
    ("https://api.groq.com/openai/v1", False),
    ("http://8.8.8.8/v1", False),
    ("", False),
])
def test_lab_url(url, expected):
    assert is_lab_url(url) is expected


def test_named_lab_host_is_allowed_only_when_listed():
    assert not is_lab_url("http://machvis-gpu.seecs.edu.pk/v1")
    assert is_lab_url("http://machvis-gpu.seecs.edu.pk/v1", ["machvis-gpu.seecs.edu.pk"])


def test_hosted_providers_refused_for_campus(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test")
    monkeypatch.setenv("GROQ_API_KEY", "gsk-test")
    for provider in ("anthropic", "groq"):
        with pytest.raises(EgressRefused, match="campus"):
            build_client(provider, "m", None, None, data_class="campus")
    with pytest.raises(EgressRefused):
        check_egress("openai_compatible", "https://api.openai.com/v1", "campus")
    check_egress("openai_compatible", "http://localhost:11434/v1", "campus")
    # On public data the hosted client may still be built as an experiment.
    assert build_client("anthropic", "m", None, None, data_class="public").name == "anthropic"


def test_campus_agent_makes_no_outbound_call(tmp_path, monkeypatch):
    """The whole agent path on a campus site, with hosted keys present, never posts off the lab network."""
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test")
    monkeypatch.setenv("GROQ_API_KEY", "gsk-test")
    calls: list[str] = []

    def fake_post(url, *a, **k):
        calls.append(str(url))
        raise httpx.ConnectError("blocked in test")

    monkeypatch.setattr(httpx, "post", fake_post)
    ctx = campus_ctx(tmp_path, provider="anthropic", model="claude-x", api_key_env="ANTHROPIC_API_KEY",
                     fallback_provider="groq", fallback_model="x", vlm_base_url="https://vision.example.com/v1")
    tool = ToolSpec("lookup", "test lookup", {"type": "object", "properties": {}},
                    lambda: {"result": {}, "claims": [{"text": "a stored fact", "topic": "fact:1", "direct_data": True}]}, "store")
    orch = Orchestrator(ctx, [tool], frame_lookup=lambda target: None)
    assert [type(c) for c in orch.clients] == [ScriptedPlanner]
    refused = ctx.log.records(kind="agent_provider_unavailable")
    assert {r["payload"]["provider"] for r in refused} == {"anthropic", "groq"}
    orch.run(question="Was P3 seen near camera 2?")
    assert all(is_lab_url(u) for u in calls), calls
    # The vision tool refuses an external endpoint before reading any frame.
    assert orch._look_at_frames("e1", "anything")["result"]["status"] == "refused"
