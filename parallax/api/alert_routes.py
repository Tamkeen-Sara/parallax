"""Alert endpoints (Phase A P1).

``/api/alerts``: the alert centre. List alerts by state, kind or camera; read one; move it through
its lifecycle (acknowledge, resolve, false alarm, with a note); register a phone or browser for
push notifications. Operators may act on alerts, viewers may read them.

``/api/alert-rules``: the site's rules. Only a site administrator of this site, or an
administrator, may read or change them; every change is logged. A rule that uses attire is
refused with the reason.

``/api/alerts/test-signal``: an administrator sends a scripted signal of any kind through the
engine, so each kind can be shown to fire end to end on a site (the P1 acceptance). The signal and
its result are logged as such; it is never mistaken for footage.
"""

from __future__ import annotations

from typing import Any, Callable, Optional

from fastapi import APIRouter, Body, HTTPException, Request

from parallax.alerts.delivery import register_token
from parallax.alerts.engine import STATES, AlertEngine, AlertError, Signal
from parallax.alerts.rules import KINDS, RuleError
from parallax.core.context import Context


def alert_router(ctx: Context, engine: AlertEngine, caller: Callable[[Request], str], sim_time: Callable[[], Optional[float]]) -> APIRouter:
    r = APIRouter(tags=["alerts"])

    @r.get("/api/alerts")
    def alerts(state: Optional[str] = None, kind: Optional[str] = None, camera_id: Optional[str] = None, limit: int = 100) -> list[dict[str, Any]]:
        if state is not None and state not in STATES:
            raise HTTPException(400, f"state is one of {', '.join(STATES)}")
        rows = ctx.store.query("alert", status=state, camera_id=camera_id, limit=max(1, min(limit, 1000)) * (4 if kind else 1))
        if kind:
            rows = [a for a in rows if a["kind"] == kind][:limit]
        return rows

    @r.get("/api/alerts/summary")
    def summary() -> dict[str, Any]:
        rows = ctx.store.query("alert", limit=10_000)
        out: dict[str, Any] = {"by_state": {s: 0 for s in STATES}, "open_by_kind": {k: 0 for k in KINDS}, "open_by_severity": {}}
        for a in rows:
            out["by_state"][a["state"]] = out["by_state"].get(a["state"], 0) + 1
            if a["state"] in ("raised", "acknowledged"):
                out["open_by_kind"][a["kind"]] = out["open_by_kind"].get(a["kind"], 0) + 1
                out["open_by_severity"][a["severity"]] = out["open_by_severity"].get(a["severity"], 0) + 1
        return out

    @r.post("/api/alerts/push-tokens")
    def push_token(request: Request, body: dict[str, Any] = Body(...)) -> dict[str, Any]:
        try:
            return register_token(ctx, caller(request), str(body.get("token", "")), str(body.get("platform", "web")))
        except ValueError as e:
            raise HTTPException(400, str(e)) from e

    @r.post("/api/alerts/test-signal")
    def test_signal(request: Request, body: dict[str, Any] = Body(...)) -> dict[str, Any]:
        kind = body.get("kind")
        if kind not in KINDS:
            raise HTTPException(400, f"kind is one of {', '.join(KINDS)}")
        who = caller(request)
        ts = float(body.get("ts") or sim_time() or 0.0)
        sig = Signal(kind, body.get("camera_id"), ts, str(body.get("subject") or f"test:{kind}"), "test_signal", dict(body.get("facts") or {}),
                     [str(x) for x in body.get("refs", [])])
        ctx.log.append("alert_test_signal", who, {"kind": kind, "camera_id": sig.camera_id, "ts": ts, "subject": sig.subject, "facts": sig.facts})
        raised = engine.signal(sig)
        return {"raised": raised, "rules_checked": [x.rule_id for x in engine.rules.enabled(kind)]}

    @r.get("/api/alerts/{alert_id}")
    def alert(alert_id: str) -> dict[str, Any]:
        doc = ctx.store.get("alert", alert_id)
        if doc is None:
            raise HTTPException(404, "unknown alert")
        return {"alert": doc, "log": [x for x in ctx.log.records() if (x.get("payload") or {}).get("alert_id") == alert_id]}

    def _step(to: str) -> Callable[..., dict[str, Any]]:
        def step(alert_id: str, request: Request, body: dict[str, Any] = Body(default={})) -> dict[str, Any]:
            try:
                return engine.transition(alert_id, to, caller(request), str(body.get("note", ""))[:2000])
            except KeyError as e:
                raise HTTPException(404, "unknown alert") from e
            except AlertError as e:
                raise HTTPException(409, str(e)) from e
        return step

    r.post("/api/alerts/{alert_id}/acknowledge")(_step("acknowledged"))
    r.post("/api/alerts/{alert_id}/resolve")(_step("resolved"))
    r.post("/api/alerts/{alert_id}/false-alarm")(_step("false_alarm"))

    @r.get("/api/alert-rules")
    def rules() -> list[dict[str, Any]]:
        return [x.model_dump(mode="json") for x in engine.rules.all()]

    @r.post("/api/alert-rules")
    def save_rule(request: Request, body: dict[str, Any] = Body(...)) -> dict[str, Any]:
        try:
            return engine.rules.save(body, caller(request)).model_dump(mode="json")
        except RuleError as e:
            raise HTTPException(400, str(e)) from e

    @r.put("/api/alert-rules/{rule_id}")
    def update_rule(rule_id: str, request: Request, body: dict[str, Any] = Body(...)) -> dict[str, Any]:
        if engine.rules.get(rule_id) is None:
            raise HTTPException(404, "unknown rule")
        return save_rule(request, {**body, "rule_id": rule_id})

    @r.delete("/api/alert-rules/{rule_id}")
    def delete_rule(rule_id: str, request: Request) -> dict[str, Any]:
        if not engine.rules.delete(rule_id, caller(request)):
            raise HTTPException(404, "unknown rule")
        return {"deleted": rule_id}

    return r
