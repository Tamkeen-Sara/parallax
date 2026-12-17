"""The agentic orchestrator (Tier 3).

It takes over uncertain cases from Tier 2 and operator questions. Each round, the reasoning model
reads the case file and the evidence board as text, decides what is missing, and calls module
tools; every finding lands on the evidence board. When the evidence is enough, or a budget runs
out, it concludes with one of: normal, abnormal (with severity), insufficient, unknown kind, or an
answer. The model only reasons. The board, the stop rule and the guardrails run in code:

- round, time and cost budgets;
- a harm that Tier 2 already confirmed is never downgraded;
- every explanation sentence must cite verified claims, otherwise it is removed, and a verdict
  left without support becomes "insufficient";
- frames never go to an external provider: the external model receives text only, and the
  vision tool only talks to a vision-language model on the lab network.

Every prompt, response, tool call, result, claim and guardrail decision is written to the
hash-chained log, so a verdict can be replayed exactly later even if the API model changes.
"""

from __future__ import annotations

import base64
import hashlib
import json
import time
import uuid
from pathlib import Path
from typing import Any, Callable, Optional

import cv2
import httpx

from parallax.core.schemas import Case, Severity, Verdict
from parallax.core.sitetime import local
from parallax.modules.base import ToolSpec
from parallax.orchestrator.board import EvidenceBoard
from parallax.orchestrator.llm import (
    LLMClient,
    LLMError,
    LLMResponse,
    ScriptedPlanner,
    ToolCall,
    build_client,
    is_lab_url,
)

PLAYBOOKS = Path(__file__).with_name("playbooks.md")

SYSTEM = """You are the reasoning agent of Parallax, a campus surveillance platform. You investigate one case at a time.
You never see images. You see a case file and an evidence board, and you call tools to gather evidence.
Rules:
1. Each round, think about what you already know and what is missing, then call one to three tools.
2. Prefer tools that read stored data. Model outputs are candidates until a second independent source agrees.
3. Conclude with the conclude tool as soon as the evidence is enough, or when nothing useful is left to ask.
4. In the conclusion, every sentence must cite claim ids from the board, like ["C2", "C5"]. Cite only verified claims.
5. If the evidence does not support a decision, conclude "insufficient". Abstaining is better than guessing.
6. People are pseudonymous ids such as P3. Never speculate about names, faces or identity documents.
The playbooks below are guidance, not rules. You may depart from them when the case needs it.
"""

ABLATIONS = ("none", "no_abstention", "no_board")
# Under no_abstention the model must commit; rule 5 of SYSTEM is replaced by this sentence.
NO_ABSTENTION_RULE = '5. You must decide. "insufficient" is not available; choose the verdict the evidence leans to.'
NO_BOARD_RULES = ('4. In the conclusion, every sentence must cite claim ids from the board, like ["C2", "C5"]. Cite only verified claims.',
                  "4. In the conclusion, write each sentence about what the tools returned.")

CONCLUDE_TOOL = {
    "name": "conclude",
    "description": "Finish the case. verdict is one of normal, abnormal, insufficient, unknown_kind (for events) or answer, insufficient (for questions). explanation is a list of sentences, each citing verified claim ids.",
    "parameters": {
        "type": "object",
        "properties": {
            "verdict": {"type": "string", "enum": ["normal", "abnormal", "insufficient", "unknown_kind", "answer"]},
            "severity": {"type": "string", "enum": ["info", "low", "medium", "high", "critical"]},
            "explanation": {
                "type": "array",
                "items": {"type": "object", "properties": {"text": {"type": "string"}, "claim_ids": {"type": "array", "items": {"type": "string"}}}, "required": ["text", "claim_ids"]},
            },
        },
        "required": ["verdict", "explanation"],
    },
}


def _is_private(url: str, lab_hosts: tuple[str, ...] | list[str] = ()) -> bool:
    return is_lab_url(url, lab_hosts)


class Orchestrator:
    def __init__(self, ctx, tools: list[ToolSpec], frame_lookup: Optional[Callable[[str], Optional[Any]]] = None):
        self.ctx = ctx
        self.cfg = ctx.settings.agent
        self.tools: dict[str, ToolSpec] = {t.name: t for t in tools}
        self.frame_lookup = frame_lookup
        self.playbooks = PLAYBOOKS.read_text() if PLAYBOOKS.exists() else ""
        if self.cfg.vlm_base_url:
            self.tools["look_at_frames"] = ToolSpec(
                "look_at_frames",
                "Ask the lab's vision-language model (Qwen3-VL-2B, local) a yes or no question about the evidence frame of an event or tracklet. Give the label you expect if the answer is yes.",
                {"type": "object", "properties": {"target": {"type": "string"}, "question": {"type": "string"}, "expected": {"type": "string"}}, "required": ["target", "question"]},
                self._look_at_frames,
                "vlm",
            )
        self.clients = self._clients()

    def _clients(self) -> list[LLMClient]:
        chain = []
        # fallback_base_url defaults to a local Ollama server; it applies only to that kind of
        # fallback, never to a hosted provider such as Groq, which has its own endpoint.
        fb_base = self.cfg.fallback_base_url if self.cfg.fallback_provider == "openai_compatible" else None
        fb_key = self.cfg.api_key_env if self.cfg.fallback_provider == self.cfg.provider else None
        for provider, model, base, key in (
            (self.cfg.provider, self.cfg.model, self.cfg.base_url, self.cfg.api_key_env),
            (self.cfg.fallback_provider, self.cfg.fallback_model, fb_base, fb_key),
        ):
            if not provider:
                continue
            try:
                chain.append(build_client(provider, model or "", base, key,
                                          data_class=self.ctx.settings.data_class, lab_hosts=self.cfg.lab_hosts,
                                          timeout=self.cfg.llm_timeout_s))
            except LLMError as e:
                self.ctx.log.append("agent_provider_unavailable", "orchestrator", {"provider": provider, "model": model, "reason": str(e)})
        if not any(isinstance(c, ScriptedPlanner) for c in chain):
            chain.append(ScriptedPlanner())
        return chain

    # Vision tool: the frame goes only to a model on the lab network.
    def _look_at_frames(self, target: str, question: str, expected: Optional[str] = None) -> dict[str, Any]:
        if not self.cfg.vlm_base_url or not _is_private(self.cfg.vlm_base_url, self.cfg.lab_hosts):
            return {"result": {"status": "refused", "reason": "frames may only be sent to a vision model on the lab network"}, "claims": []}
        img = self.frame_lookup(target) if self.frame_lookup else None
        if img is None:
            return {"result": {"status": "no_frame"}, "claims": []}
        ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
        b64 = base64.b64encode(buf.tobytes()).decode()
        body = {
            "model": self.cfg.vlm_model,
            "messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}}, {"type": "text", "text": f"{question} Describe what you see in one sentence, then answer YES or NO on the last line."}]}],
            "temperature": 0,
            "max_tokens": 120,
        }
        try:
            r = httpx.post(self.cfg.vlm_base_url.rstrip("/") + "/chat/completions", json=body, timeout=30)
            r.raise_for_status()
            answer = r.json()["choices"][0]["message"]["content"].strip()
        except Exception as e:
            return {"result": {"status": "unavailable", "reason": str(e)[:200]}, "claims": []}
        yes = answer.strip().splitlines()[-1].strip().upper().startswith("YES")
        topic_value = (expected or "yes") if yes else "normal"
        return {
            "result": {"status": "ok", "answer": answer},
            "claims": [{"text": f"The vision model says: {answer.splitlines()[0][:200]}", "topic": f"event_kind:{target}={topic_value}", "confidence": 0.7, "direct_data": False, "evidence_refs": []}],
        }

    def tool_schemas(self, ablation: str = "none") -> list[dict[str, Any]]:
        conclude = CONCLUDE_TOOL
        if ablation == "no_abstention":
            conclude = json.loads(json.dumps(CONCLUDE_TOOL))
            enum = conclude["parameters"]["properties"]["verdict"]["enum"]
            enum.remove("insufficient")
        return [t.schema() for t in self.tools.values()] + [conclude]

    @staticmethod
    def system_prompt(ablation: str = "none") -> str:
        """The system prompt, with the rule an ablation switches off replaced."""
        text = SYSTEM
        if ablation == "no_abstention":
            text = text.replace('5. If the evidence does not support a decision, conclude "insufficient". Abstaining is better than guessing.', NO_ABSTENTION_RULE)
        elif ablation == "no_board":
            text = text.replace("You see a case file and an evidence board, and you call tools", "You see a case file and the output of the tools you call, and you call tools")
            text = text.replace(*NO_BOARD_RULES)
        return text

    def case_file(self, case: Case, event: Optional[dict[str, Any]]) -> str:
        cams = {c.camera_id: c for c in self.ctx.settings.cameras}
        if event:
            cam = cams.get(event["camera_id"])
            t2 = event.get("payload", {}).get("tier2", {})
            protected = event["kind"] in self.ctx.settings.cascade.protected_harms
            return "\n".join(
                [
                    f"Case {case.case_id}: an uncertain event escalated from Tier 2." if event["status"] == "escalated" else f"Case {case.case_id}: Tier 2 confirmed a harm and alerted the operator; explain it.",
                    f"Event id: {event['event_id']}. Kind flagged: {event['kind']}. Camera: {event['camera_id']} ({cam.name if cam else ''}, {cam.location if cam else ''}).",
                    f"Time: {_fmt(event['ts_start'])} to {_fmt(event['ts_end'])} (unix {event['ts_start']:.0f} to {event['ts_end']:.0f}).",
                    f"Involved tracklets: {', '.join(event.get('tracklet_ids') or []) or 'none linked'}.",
                    f"Tier 1 finding: {event.get('payload', {}).get('tier1', '')}. Tier 2 finding: {json.dumps(t2)}.",
                    f"Tier 2 status: {event['status']}. This kind is on the protected list: {protected}.",
                ]
            )
        return "\n".join(
            [
                f"Case {case.case_id}: an operator question.",
                f"Question: {case.question}",
                f"Cameras: {', '.join(f'{c.camera_id} ({c.name})' for c in self.ctx.settings.cameras)}.",
                f"People known so far: {self.ctx.store.count('identity')} pseudonymous identities.",
            ]
        )

    def run(self, event: Optional[dict[str, Any]] = None, question: Optional[str] = None, replay: Optional[dict[str, Any]] = None, case_id: Optional[str] = None) -> Case:
        """Run one case. With ``replay``, model responses and tool results come from the log.
        ``case_id`` names the case; the runtime derives it from the event, so the same event always
        opens the same case. Operator questions get a random id. A replay runs under the ablation
        recorded with the case, whatever the site's setting is now."""
        ablation = (replay.get("ablation") or "none") if replay else self.cfg.ablation
        if ablation not in ABLATIONS:
            raise ValueError(f"unknown agent ablation {ablation!r}; expected one of {ABLATIONS}")
        case = Case(
            case_id=replay["case_id"] if replay else (case_id or f"case-{uuid.uuid4().hex[:10]}"),
            origin="event" if event else "question",
            event_id=event["event_id"] if event else None,
            question=question,
            opened_at=replay["opened_at"] if replay else time.time(),
            ablation=ablation,
        )
        log = (lambda *a, **k: None) if replay else self.ctx.log.append
        board = EvidenceBoard()
        file_text = self.case_file(case, event)
        log("case_open", "orchestrator", {"origin": case.origin, "event_id": case.event_id, "question": question, "case_file": file_text, "ablation": ablation},
            case_id=case.case_id)
        system = self.system_prompt(ablation) + "\n" + self.playbooks
        schemas = self.tool_schemas(ablation)
        history: list[dict[str, Any]] = []
        identities: list[str] = []
        clients = [replay["client"]] if replay else list(self.clients)
        client = clients[0]
        t_start = time.time()
        final: Optional[dict[str, Any]] = None
        tool_results = iter(replay["tool_results"]) if replay else None
        recent_events = [e["event_id"] for e in self.ctx.store.query("event", limit=5)] if not event else []
        while True:
            case.rounds += 1
            if case.rounds > self.cfg.max_rounds:
                case.guardrail_notes.append(f"round budget of {self.cfg.max_rounds} reached")
                break
            if not replay and time.time() - t_start > self.cfg.max_seconds:
                case.guardrail_notes.append(f"time budget of {self.cfg.max_seconds:.0f} s reached")
                break
            if case.cost_usd > self.cfg.max_cost_usd:
                case.guardrail_notes.append(f"cost budget of ${self.cfg.max_cost_usd} reached")
                break
            user = self._round_prompt(file_text, board, history, ablation)
            state = {"event": event, "question": question, "claims": board.as_state(), "history": history, "round": case.rounds, "identities": identities, "recent_events": recent_events}
            log("llm_request", "orchestrator", {"provider": client.name, "model": client.model, "round": case.rounds, "system_sha256": hashlib.sha256(system.encode()).hexdigest()[:16], "user": user, "tools": sorted(self.tools)}, case_id=case.case_id)
            try:
                resp: LLMResponse = client.complete(system, user, schemas, state)
            except LLMError as e:
                log("llm_error", "orchestrator", {"provider": client.name, "error": str(e)[:300]}, case_id=case.case_id)
                clients.pop(0)
                if not clients:
                    case.guardrail_notes.append("no reasoning model reachable")
                    break
                client = clients[0]
                case.guardrail_notes.append(f"switched to fallback provider {client.name}")
                case.rounds -= 1
                continue
            case.model = resp.model or client.model
            case.cost_usd += (resp.input_tokens * self.cfg.input_cost_per_mtok + resp.output_tokens * self.cfg.output_cost_per_mtok) / 1e6
            log("llm_response", "orchestrator", resp.to_record(), case_id=case.case_id)
            if not resp.calls:
                case.guardrail_notes.append("model returned no tool call")
                break
            concl = next((c for c in resp.calls if c.name == "conclude"), None)
            if concl is not None:
                final = concl.arguments
                break
            for call in resp.calls[:3]:
                if replay:
                    rec = next(tool_results)
                    out = rec["output"]
                else:
                    out = self._call(call)
                    log("tool_call", "orchestrator", {"name": call.name, "arguments": call.arguments, "output": out}, case_id=case.case_id)
                history.append({"name": call.name, "arguments": call.arguments, "summary": _summary(out), "raw": _raw(out)})
                for cl in out.get("claims", []):
                    board.add(cl["text"], out.get("_source") or call.name, cl.get("topic", ""), cl.get("confidence", 0.5), cl.get("direct_data", False), cl.get("evidence_refs"), cl.get("detail"))
                    if cl.get("topic", "").startswith(("identity:", "search_rank:")):
                        gid = cl["topic"].split("=")[-1]
                        if gid and gid != "None" and gid not in identities:
                            identities.append(gid)
        self._conclude(case, board, final, event, ablation)
        case.claims = board.claims
        case.closed_at = case.opened_at + (time.time() - t_start) if not replay else replay.get("closed_at")
        rec = log("verdict", "orchestrator", {"verdict": case.verdict.value if case.verdict else None, "severity": case.severity.value if case.severity else None, "explanation": case.explanation, "guardrails": case.guardrail_notes, "model": case.model, "rounds": case.rounds}, case_id=case.case_id)
        if rec:
            case.log_head = rec["hash"]
        return case

    def _call(self, call: ToolCall) -> dict[str, Any]:
        spec = self.tools.get(call.name)
        if spec is None:
            return {"result": {"error": f"unknown tool {call.name}"}, "claims": [], "_source": call.name}
        try:
            args = {k: v for k, v in call.arguments.items() if k in spec.parameters.get("properties", {})}
            out = spec.fn(**args)
            out = json.loads(json.dumps(out, default=str))
        except Exception as e:
            out = {"result": {"error": f"{type(e).__name__}: {e}"}, "claims": []}
        out["_source"] = spec.module or spec.name
        return out

    def _round_prompt(self, file_text: str, board: EvidenceBoard, history: list[dict[str, Any]], ablation: str = "none") -> str:
        if ablation == "no_board":
            # Without the board the model sees what the tools returned, not claims with ids and checks.
            hist = "\n".join(f"- {h['name']}({json.dumps(h['arguments'])}) -> {h['raw']}" for h in history) or "- nothing yet"
            return f"CASE FILE\n{file_text}\n\nTOOLS CALLED SO FAR AND WHAT THEY RETURNED\n{hist}\n\nDecide the next tool calls, or conclude."
        hist = "\n".join(f"- {h['name']}({json.dumps(h['arguments'])}) -> {h['summary']}" for h in history) or "- nothing yet"
        return f"CASE FILE\n{file_text}\n\nTOOLS CALLED SO FAR\n{hist}\n\nEVIDENCE BOARD\n{board.as_text()}\n\nDecide the next tool calls, or conclude."

    def _conclude(self, case: Case, board: EvidenceBoard, final: Optional[dict[str, Any]], event: Optional[dict[str, Any]],
                  ablation: str = "none") -> None:
        verified = board.verified_ids()
        if final is None:
            case.verdict = Verdict.insufficient
            case.guardrail_notes.append("no conclusion reached within budget")
            final = {"explanation": []}
        else:
            try:
                case.verdict = Verdict(final.get("verdict", "insufficient"))
            except ValueError:
                case.verdict = Verdict.insufficient
                case.guardrail_notes.append(f"unknown verdict {final.get('verdict')!r} replaced by insufficient")
        if ablation == "no_abstention" and case.verdict == Verdict.insufficient:
            # The ablation must commit: an event takes the Tier 2 flag as abnormal, a question gets an answer.
            case.verdict = Verdict.abnormal if event else Verdict.answer
            case.guardrail_notes.append(f"ablation no_abstention: no decision, verdict set to {case.verdict.value}")
        kept = []
        for s in final.get("explanation") or []:
            ids = [i for i in (s.get("claim_ids") or []) if isinstance(i, str)]
            if ablation == "no_board":
                # Nothing to check sentences against: they are kept as written, and soundness is scored later.
                kept.append({"text": s.get("text", ""), "claim_ids": ids})
            elif ids and all(i in verified for i in ids):
                kept.append({"text": s.get("text", ""), "claim_ids": ids})
            else:
                case.guardrail_notes.append(f"removed a sentence citing unverified or missing claims: {ids}")
        case.explanation = kept
        if not kept and case.verdict in (Verdict.abnormal, Verdict.normal, Verdict.answer) and ablation == "none":
            case.guardrail_notes.append("no supported sentence left, verdict changed to insufficient")
            case.verdict = Verdict.insufficient
        if event:
            protected = event["kind"] in self.ctx.settings.cascade.protected_harms
            if protected and event.get("status") == "confirmed" and case.verdict != Verdict.abnormal:
                case.guardrail_notes.append(f"Tier 2 confirmed a {event['kind']}; a recognised harm is never downgraded, verdict kept abnormal")
                case.verdict = Verdict.abnormal
            sev = final.get("severity") or event.get("severity")
            try:
                case.severity = Severity(sev) if case.verdict == Verdict.abnormal else None
            except ValueError:
                case.severity = Severity.medium


def _raw(out: dict[str, Any]) -> str:
    """A tool's result as it came back, without the board's claims, for the no_board ablation."""
    return json.dumps(out.get("result", {}), default=str)[:800]


def _summary(out: dict[str, Any]) -> str:
    claims = out.get("claims") or []
    if claims:
        return " | ".join(c["text"] for c in claims)[:600]
    res = out.get("result", {})
    return json.dumps(res, default=str)[:300]


def _fmt(ts: float) -> str:

    return local(ts).strftime("%d %b %Y %H:%M:%S")
