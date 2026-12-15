"""Replay a verdict from the hash-chained log.

Replay does not call the model again and does not re-run tools against today's store, both of
which may have changed. It first verifies the log chain, then feeds the recorded model responses
and the recorded tool outputs through the same reasoning loop, board and guardrails, and checks
that the same verdict and the same explanation come out. This is the forensic claim of the
project: reproducibility comes from the record, not from model determinism.
"""

from __future__ import annotations

from typing import Any

from parallax.orchestrator.llm import ReplayClient


def replay_case(ctx, case_id: str, orchestrator=None) -> dict[str, Any]:
    # A case closed before the log was archived is read from the archived log, and only the part of
    # that log before any break in its chain counts as intact.
    found = ctx.log.case_records(case_id)
    chain = {"ok": found["chain_ok"]}
    recs = found["records"]
    if not recs:
        return {"ok": False, "reason": f"no log records for {case_id}", "chain_ok": chain["ok"]}
    opened = next((r for r in recs if r["kind"] == "case_open"), None)
    verdict = next((r for r in recs if r["kind"] == "verdict"), None)
    if opened is None or verdict is None:
        return {"ok": False, "reason": "case is incomplete in the log", "chain_ok": chain["ok"]}
    responses = [r["payload"] for r in recs if r["kind"] == "llm_response"]
    tools = [{"output": r["payload"]["output"]} for r in recs if r["kind"] == "tool_call"]
    event = None
    if opened["payload"].get("event_id"):
        doc = ctx.store.get("case", case_id) or {}
        event = doc.get("event_snapshot") or ctx.store.get("event", opened["payload"]["event_id"])
    if orchestrator is None:
        from parallax.orchestrator.agent import Orchestrator

        orchestrator = Orchestrator(ctx, [])
    case = orchestrator.run(
        event=event,
        question=opened["payload"].get("question"),
        replay={"case_id": case_id, "opened_at": opened["ts"], "closed_at": verdict["ts"], "client": ReplayClient(responses), "tool_results": tools,
                "ablation": opened["payload"].get("ablation") or "none"},
    )
    original = verdict["payload"]
    same_verdict = (case.verdict.value if case.verdict else None) == original.get("verdict")
    same_expl = case.explanation == original.get("explanation")
    return {
        "ok": bool(chain["ok"] and same_verdict and same_expl),
        "chain_ok": chain["ok"],
        "original_verdict": original.get("verdict"),
        "replayed_verdict": case.verdict.value if case.verdict else None,
        "explanation_identical": same_expl,
        **({} if chain["ok"] else {"reason": f"the chain of {found['source']} does not vouch for every record of this case"}),
        "records_checked": len(recs),
        "log_source": found["source"],
        "model_responses": len(responses),
        "tool_results": len(tools),
    }
