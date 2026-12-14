"""Evidence board rules, guardrails in code, and replay from the hash-chained log."""

from parallax.core.config import Settings
from parallax.core.context import Context
from parallax.core.schemas import ClaimStatus, Verdict
from parallax.modules.base import ToolSpec
from parallax.orchestrator.agent import Orchestrator
from parallax.orchestrator.board import EvidenceBoard
from parallax.orchestrator.llm import LLMClient, LLMResponse, ToolCall
from parallax.orchestrator.replay import replay_case


def ctx_for(tmp_path):
    s = Settings()
    s.store.url = f"sqlite:///{tmp_path}/p.db"
    s.store.evidence_dir = str(tmp_path / "ev")
    s.store.eventlog_path = str(tmp_path / "log.jsonl")
    s.store.artifacts_dir = str(tmp_path / "art")
    s.agent.provider = "scripted"
    s.agent.fallback_provider = None
    return Context.from_settings(s)


def test_board_verifies_direct_data_and_agreement():
    b = EvidenceBoard()
    c1 = b.add("stored fact", "reid", "trajectory:P1", direct_data=True)
    c2 = b.add("model says fall", "anomaly", "event_kind:e1=fall", 0.8)
    assert c1.status == ClaimStatus.verified and c2.status == ClaimStatus.candidate
    c3 = b.add("vision model says fall", "vlm", "event_kind:e1=fall", 0.7)
    assert c2.status == ClaimStatus.verified and c3.status == ClaimStatus.verified
    c4 = b.add("other model says normal", "other", "event_kind:e1=normal", 0.6)
    assert c4.status == ClaimStatus.unclear


def test_same_source_twice_is_not_independent():
    b = EvidenceBoard()
    b.add("a", "anomaly", "event_kind:e=fall")
    c = b.add("b", "anomaly", "event_kind:e=fall")
    assert c.status == ClaimStatus.candidate


class FixedClient(LLMClient):
    """A stand-in model that calls one tool, then concludes with whatever it is given."""

    name = "fixed"
    model = "fixed-test-model"

    def __init__(self, conclusion):
        self.conclusion = conclusion
        self.n = 0

    def complete(self, system, user, tools, state=None):
        self.n += 1
        if self.n == 1:
            return LLMResponse([ToolCall("lookup", {"x": "1"})], model=self.model, input_tokens=100, output_tokens=20)
        return LLMResponse([ToolCall("conclude", self.conclusion)], model=self.model, input_tokens=100, output_tokens=20)


def lookup_tool():
    return ToolSpec(
        "lookup",
        "test lookup",
        {"type": "object", "properties": {"x": {"type": "string"}}},
        lambda x: {"result": {"x": x}, "claims": [{"text": "a stored fact", "topic": "fact:1", "direct_data": True}, {"text": "a model guess", "topic": "guess:1=yes"}]},
        "store",
    )


def test_unsupported_sentences_are_removed_and_verdict_abstains(tmp_path):
    ctx = ctx_for(tmp_path)
    orch = Orchestrator(ctx, [lookup_tool()])
    orch.clients = [FixedClient({"verdict": "abnormal", "explanation": [{"text": "guess", "claim_ids": ["C2"]}]})]
    case = orch.run(question="anything")
    assert case.explanation == []
    assert case.verdict == Verdict.insufficient
    assert any("unverified" in n for n in case.guardrail_notes)


def test_confirmed_harm_is_never_downgraded(tmp_path):
    ctx = ctx_for(tmp_path)
    orch = Orchestrator(ctx, [lookup_tool()])
    orch.clients = [FixedClient({"verdict": "normal", "explanation": [{"text": "fact", "claim_ids": ["C1"]}]})]
    event = {"event_id": "e1", "kind": "fall", "camera_id": "cam01", "ts_start": 0, "ts_end": 1, "status": "confirmed", "severity": "critical", "tracklet_ids": [], "payload": {}}
    case = orch.run(event=event)
    assert case.verdict == Verdict.abnormal
    assert any("never downgraded" in n for n in case.guardrail_notes)


def test_replay_reproduces_verdict_from_log(tmp_path):
    ctx = ctx_for(tmp_path)
    orch = Orchestrator(ctx, [lookup_tool()])
    orch.clients = [FixedClient({"verdict": "answer", "explanation": [{"text": "fact", "claim_ids": ["C1"]}]})]
    case = orch.run(question="what happened")
    ctx.store.put("case", case.case_id, case.model_dump(mode="json"))
    res = replay_case(ctx, case.case_id, orch)
    assert res["ok"] and res["replayed_verdict"] == "answer"


def test_tampered_log_fails_replay(tmp_path):
    ctx = ctx_for(tmp_path)
    orch = Orchestrator(ctx, [lookup_tool()])
    orch.clients = [FixedClient({"verdict": "answer", "explanation": [{"text": "fact", "claim_ids": ["C1"]}]})]
    case = orch.run(question="what happened")
    p = ctx.log.path
    p.write_text(p.read_text().replace("a stored fact", "an altered fact", 1))
    res = replay_case(ctx, case.case_id, orch)
    assert res["chain_ok"] is False and res["ok"] is False


def test_a_local_model_is_never_stopped_by_the_cost_budget():
    # A local model costs nothing per token; only a hosted API site sets prices. A long case on the
    # default settings therefore stays inside the cost budget and is bounded by rounds and time.
    from parallax.core.config import AgentConfig

    cfg = AgentConfig(provider="openai_compatible")
    cost = (2_000_000 * cfg.input_cost_per_mtok + 500_000 * cfg.output_cost_per_mtok) / 1e6
    assert cost == 0 and cost <= cfg.max_cost_usd
