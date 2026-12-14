"""Alert endpoints (Phase A P1).

``/api/alerts``: the alert centre. List alerts by state, kind or camera; read one; move it through
its lifecycle (acknowledge, resolve, false alarm, with a note); register a phone or browser for
push notifications, choose which alert kinds and severities reach you on this site, and remove a
registered device (``/api/alerts/my-notifications``). Operators may act on alerts, viewers may read them.

``/api/alert-rules``: the site's rules. Only a site administrator of this site, or an
administrator, may read or change them; every change is logged. A rule that uses attire is
refused with the reason.

``/api/watchlist``: identities operators asked to be alerted about, each with a reason and an
expiry. Operators read and change it; viewers do not see it. Every change is logged with who made
it, and ``/api/watchlist/history`` lists those changes. Identity rules with ``watchlist: true``
alert on sightings of anyone listed whose entry has not expired.

``/api/alerts/test-signal``: an administrator sends a scripted signal of any kind through the
engine, so each kind can be shown to fire end to end on a site (the P1 acceptance). The signal and
its result are logged as such; it is never mistaken for footage.
"""

from __future__ import annotations

import time
from typing import Any, Callable, Optional

from fastapi import APIRouter, Body, HTTPException, Request

from parallax.alerts.delivery import SEVERITIES, Delivery, forget_token, preference, register_token, save_preference
from parallax.alerts.engine import STATES, AlertEngine, AlertError, Signal
from parallax.alerts.rules import KINDS, RuleError
from parallax.alerts.watchlist import WatchlistError
from parallax.core.context import Context


def alert_router(ctx: Context, engine: AlertEngine, caller: Callable[[Request], str], sim_time: Callable[[], Optional[float]],
                 take_event: Callable[[str, str], Any] = lambda event_id, who: None) -> APIRouter:
    """``take_event`` marks an anomaly event as taken when its alert is, so both screens agree."""
    r = APIRouter(tags=["alerts"])

    def with_decider(a: dict[str, Any]) -> dict[str, Any]:
        """Adds ``decided_by``, the model that closed the case, to an alert raised by an agent verdict. The
        scripted planner is not the reasoning agent, so the screen must be able to tell them apart."""
        if a["kind"] != "anomaly" or a["facts"].get("outcome") != "abnormal":
            return a
        event = ctx.store.get("event", a["subject"]) or {}
        case = ctx.store.get("case", (event.get("payload") or {}).get("case_id") or "") or {}
        return {**a, "decided_by": case.get("model")}

    @r.get("/api/alerts")
    def alerts(state: Optional[str] = None, kind: Optional[str] = None, camera_id: Optional[str] = None, limit: int = 100) -> list[dict[str, Any]]:
        if state is not None and state not in STATES:
            raise HTTPException(400, f"state is one of {', '.join(STATES)}")
        rows = ctx.store.query("alert", status=state, camera_id=camera_id, limit=max(1, min(limit, 1000)) * (4 if kind else 1))
        if kind:
            rows = [a for a in rows if a["kind"] == kind][:limit]
        return [with_decider(a) for a in rows]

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

    @r.get("/api/alerts/my-notifications")
    def my_notifications(request: Request) -> dict[str, Any]:
        """The caller's devices and alert choice on this site, and whether this site can push at all."""
        who = caller(request)
        ok, why = Delivery(ctx).push_allowed()
        devices = [{k: v for k, v in d.items() if k != "token"} for d in ctx.store.query("push_token", global_id=who, limit=50)]
        return {"pseudonym": who, "site": ctx.settings.site, "push": {"available": ok, "reason": why}, "devices": devices,
                "preference": preference(ctx, who), "kinds": list(KINDS), "severities": list(SEVERITIES)}

    @r.put("/api/alerts/my-notifications")
    def save_notifications(request: Request, body: dict[str, Any] = Body(...)) -> dict[str, Any]:
        try:
            return save_preference(ctx, caller(request), [str(k) for k in body.get("kinds") or []], str(body.get("min_severity", "info")))
        except ValueError as e:
            raise HTTPException(400, str(e)) from e

    @r.delete("/api/alerts/push-tokens/{token_id}")
    def remove_token(token_id: str, request: Request) -> dict[str, Any]:
        if not forget_token(ctx, caller(request), token_id):
            raise HTTPException(404, "No device of yours has that id.")
        return {"removed": token_id}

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
        return {"alert": with_decider(doc), "log": [x for x in ctx.log.records() if (x.get("payload") or {}).get("alert_id") == alert_id]}

    def _step(to: str) -> Callable[..., dict[str, Any]]:
        def step(alert_id: str, request: Request, body: dict[str, Any] = Body(default={})) -> dict[str, Any]:
            try:
                alert = engine.transition(alert_id, to, caller(request), str(body.get("note", ""))[:2000])
            except KeyError as e:
                raise HTTPException(404, "unknown alert") from e
            except AlertError as e:
                raise HTTPException(409, str(e)) from e
            if alert["kind"] == "anomaly":
                take_event(alert["subject"], caller(request))
            return with_decider(alert)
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

    @r.get("/api/watchlist")
    def watchlist() -> dict[str, Any]:
        now = time.time()
        uses = [{"rule_id": x.rule_id, "name": x.name} for x in engine.rules.enabled("identity") if x.condition.get("watchlist") is True]
        return {"entries": [{**e.model_dump(mode="json"), "active": e.active(now)} for e in engine.watchlist.all()],
                "max_days": engine.watchlist.max_days, "rules": uses, "now": now}

    @r.get("/api/watchlist/history")
    def watchlist_history(global_id: Optional[str] = None, limit: int = 200) -> list[dict[str, Any]]:
        return engine.watchlist.history(global_id)[: max(1, min(limit, 2000))]

    def _entry_call(fn: Callable[[], Any], global_id: str) -> dict[str, Any]:
        try:
            return {**fn().model_dump(mode="json"), "active": True}
        except KeyError as e:
            raise HTTPException(404, f"unknown identity {global_id}") from e
        except WatchlistError as e:
            raise HTTPException(400, str(e)) from e

    def _when(v: Any) -> Optional[float]:
        if v is None:
            return None
        try:
            return float(v)
        except (TypeError, ValueError) as e:
            raise HTTPException(400, "expires_at is a Unix time in seconds") from e

    @r.post("/api/watchlist")
    def watch(request: Request, body: dict[str, Any] = Body(...)) -> dict[str, Any]:
        gid = str(body.get("global_id", "")).strip()
        via = body.get("via", "identity")
        if via not in ("identity", "photo"):
            raise HTTPException(400, "via is identity or photo")
        when = _when(body.get("expires_at"))
        if when is None:
            raise HTTPException(400, "expires_at is required")
        return _entry_call(lambda: engine.watchlist.add(gid, str(body.get("reason", "")), when, caller(request), via), gid)

    @r.put("/api/watchlist/{global_id}")
    def rewatch(global_id: str, request: Request, body: dict[str, Any] = Body(...)) -> dict[str, Any]:
        reason = body.get("reason")
        return _entry_call(lambda: engine.watchlist.update(global_id, caller(request), None if reason is None else str(reason),
                                                           _when(body.get("expires_at"))), global_id)

    @r.delete("/api/watchlist/{global_id}")
    def unwatch(global_id: str, request: Request, note: str = "") -> dict[str, Any]:
        if not engine.watchlist.remove(global_id, caller(request), note[:500]):
            raise HTTPException(404, f"{global_id} is not on the watchlist")
        return {"removed": global_id}

    return r
