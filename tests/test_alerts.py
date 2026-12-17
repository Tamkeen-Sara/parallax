"""Phase A P1: the alert engine, per site rules, the lifecycle and delivery."""

from __future__ import annotations

import json
import os
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pytest
import yaml
from fastapi.testclient import TestClient

from parallax.alerts.delivery import CAMPUS_BODY, CAMPUS_TITLE, Delivery, FcmSender, push_message, recipients, register_token
from parallax.alerts.engine import AlertEngine, AlertError, HealthMonitor, MovementMonitor, Signal, matches
from parallax.alerts.rules import AlertRule, RuleBook, RuleError, check_no_attire
from parallax.alerts.watchlist import Watchlist, WatchlistError
from parallax.api import auth as A
from parallax.core.config import Settings
from parallax.core.context import Context

PASSWORD = "correct horse battery"


def _ctx(tmp_path, data_class="public", **alerts):
    return Context.from_settings(Settings(site="meva_a", data_class=data_class, alerts=alerts,
                                          store={"url": f"sqlite:///{tmp_path}/p.db", "evidence_dir": str(tmp_path / "e"),
                                                 "eventlog_path": str(tmp_path / "l.jsonl"), "artifacts_dir": str(tmp_path / "a")}))


def _engine(ctx, rules, deliver=None):
    book = RuleBook(ctx)
    book.seed([r if isinstance(r, dict) else r.model_dump(mode="json") for r in rules])
    return AlertEngine(ctx, book, deliver or (lambda alert, rule: {"web": []}))


# Rules.


@pytest.mark.parametrize("condition", [
    {"identities": ["P1"], "head_covering": "hijab"},
    {"identities": ["P1"], "filter": {"attribute": "outer_layer"}},
    {"identities": ["P1"], "note": "person in an abaya"},
    {"metric": "occupancy", "op": ">", "threshold": 3, "where": "Upper_Colour=red"},
])
def test_rules_never_use_attire(condition):
    with pytest.raises(RuleError, match="attire"):
        check_no_attire(condition)
    with pytest.raises(ValueError, match="attire"):
        AlertRule(name="x", kind="identity", condition=condition)


def test_attire_in_a_rule_name_is_refused_and_carried_items_are_allowed():
    with pytest.raises(ValueError, match="attire"):
        AlertRule(name="Hijab watch", kind="identity", condition={"identities": ["P1"]})
    AlertRule(name="Bag left", kind="anomaly", condition={"event_kinds": ["abandoned_object"], "note": "backpack or bag"})


def test_each_kind_checks_its_condition():
    with pytest.raises(ValueError, match="type"):
        AlertRule(name="m", kind="movement", condition={"camera_id": "G1"})
    with pytest.raises(ValueError, match="dwell_s"):
        AlertRule(name="m", kind="movement", condition={"camera_id": "G1", "type": "loitering"})
    with pytest.raises(ValueError, match="watchlist"):
        AlertRule(name="i", kind="identity", condition={})
    with pytest.raises(ValueError, match="op"):
        AlertRule(name="a", kind="analytics", condition={"metric": "occupancy", "op": "!=", "threshold": 1})
    with pytest.raises(ValueError, match="check"):
        AlertRule(name="h", kind="health", condition={"check": "smoke"})


def test_a_new_site_gets_the_default_rules_and_edits_are_logged(tmp_path):
    ctx = _ctx(tmp_path)
    book = RuleBook(ctx)
    assert book.seed() == 4 and book.seed() == 0
    assert {r.rule_id for r in book.all()} == {"default-anomaly", "default-watchlist", "default-offline", "default-frozen"}
    rule = book.save({"name": "Gate loitering", "kind": "movement", "condition": {"camera_id": "G1", "type": "loitering", "dwell_s": 60}}, "sadm01")
    assert book.get(rule.rule_id).updated_by == "sadm01"
    assert book.delete(rule.rule_id, "sadm01") and not book.delete(rule.rule_id, "sadm01")
    kinds = [r["kind"] for r in ctx.log.records()]
    assert kinds.count("alert_rule_saved") == 1 and kinds.count("alert_rule_deleted") == 1


def test_a_refused_rule_says_what_to_change_in_one_plain_line(tmp_path):
    book = RuleBook(_ctx(tmp_path))
    with pytest.raises(RuleError) as e:
        book.save({"name": "Gate", "kind": "movement", "condition": {"type": "loitering"}}, "sadm01")
    assert str(e.value) == "a movement rule needs camera_id"
    with pytest.raises(RuleError) as e:
        book.save({"name": "Gate", "kind": "health", "condition": {"check": "offline"}, "cooldown_s": -1}, "sadm01")
    assert str(e.value).startswith("cooldown_s: ") and "\n" not in str(e.value) and "errors.pydantic" not in str(e.value)


# Matching.


def test_matching_per_kind():
    anomaly = AlertRule(name="falls", kind="anomaly", condition={"event_kinds": ["fall"], "min_score": 0.5})
    assert matches(anomaly, Signal("anomaly", "G1", 1, "ev", "anomaly", {"event_kind": "fall", "outcome": "confirmed", "score": 0.7}))
    assert not matches(anomaly, Signal("anomaly", "G1", 1, "ev", "anomaly", {"event_kind": "fall", "outcome": "flagged", "score": 0.7}))
    assert not matches(anomaly, Signal("anomaly", "G1", 1, "ev", "anomaly", {"event_kind": "fight", "outcome": "confirmed", "score": 0.9}))
    watch = AlertRule(name="watchlist", kind="identity", condition={"identities": ["P17"], "routes": ["face"], "min_score": 0.6})
    hit = {"global_id": "P17", "verdict": "known", "score": 0.8, "route": "face"}
    assert matches(watch, Signal("identity", "G1", 1, "P17", "reid", hit))
    assert not matches(watch, Signal("identity", "G1", 1, "P17", "reid", {**hit, "verdict": "ambiguous"})), "an ambiguous verdict never alerts"
    assert not matches(watch, Signal("identity", "G1", 1, "P17", "reid", {**hit, "route": "appearance"}))
    busy = AlertRule(name="busy", kind="analytics", condition={"metric": "occupancy", "op": ">=", "threshold": 5, "camera_id": "G1"})
    assert matches(busy, Signal("analytics", "G1", 1, "G1:occupancy", "activity", {"metric": "occupancy", "value": 5}))
    assert not matches(busy, Signal("analytics", "G2", 1, "G2:occupancy", "activity", {"metric": "occupancy", "value": 9}))
    frozen = AlertRule(name="frozen", kind="health", condition={"check": "frozen", "after_s": 30})
    assert not matches(frozen, Signal("health", "G1", 1, "G1", "health", {"check": "frozen", "seconds": 10}))
    assert matches(frozen, Signal("health", "G1", 1, "G1", "health", {"check": "frozen", "seconds": 31}))


def _move(rule):
    book = type("B", (), {"enabled": lambda self, kind: [rule] if kind == "movement" else []})()
    return MovementMonitor(book)


def test_movement_patterns():
    zone = [[100, 100], [300, 100], [300, 300], [100, 300]]
    box = lambda x, y: [x - 10, y - 50, x + 10, y]  # noqa: E731  a person whose feet are at (x, y)

    entry = _move(AlertRule(rule_id="r-entry", name="z", kind="movement", condition={"camera_id": "G1", "type": "zone_entry", "zone": zone}))
    assert entry.on_frame("G1", 0, [(1, box(50, 200))]) == []
    sig = entry.on_frame("G1", 1, [(1, box(150, 200))])
    assert [s.facts["type"] for s in sig] == ["zone_entry"] and sig[0].subject == "G1:1"
    assert entry.on_frame("G1", 2, [(1, box(160, 200))]) == [], "staying inside is not a new entry"
    assert entry.on_frame("G2", 2, [(1, box(160, 200))]) == [], "another camera's people never match"

    loiter = _move(AlertRule(rule_id="r-loiter", name="l", kind="movement", condition={"camera_id": "G1", "type": "loitering", "zone": zone, "dwell_s": 30}))
    fired = [s for t in range(0, 40, 5) for s in loiter.on_frame("G1", float(t), [(2, box(200, 200))])]
    assert len(fired) == 1 and fired[0].ts == 30.0 and fired[0].facts["dwell_s"] == 30.0

    wrong = _move(AlertRule(rule_id="r-wrong", name="w", kind="movement", condition={"camera_id": "G1", "type": "wrong_way", "direction": [1, 0], "min_travel_px": 40}))
    assert wrong.on_frame("G1", 0, [(3, box(300, 200)), (4, box(100, 200))]) == []
    out = wrong.on_frame("G1", 1, [(3, box(250, 200)), (4, box(160, 200))])
    assert [s.subject for s in out] == ["G1:3"], "only the person walking against the direction"

    late = datetime(2018, 3, 7, 22, 30).timestamp()
    night = _move(AlertRule(rule_id="r-night", name="n", kind="movement", condition={"camera_id": "G1", "type": "after_hours", "hours": [7, 19]}))
    assert night.on_frame("G1", datetime(2018, 3, 7, 12).timestamp(), [(5, box(10, 10))]) == []
    assert len(night.on_frame("G1", late, [(6, box(10, 10))])) == 1


def test_health_signals():
    h = HealthMonitor(check_every_s=1.0)
    still = np.full((90, 160, 3), 80, np.uint8)
    out = [s for t in range(0, 40) for s in h.on_frame("G1", float(t), still)]
    assert out and out[-1].facts == {"check": "frozen", "seconds": 39.0}
    noisy = np.random.default_rng(0)
    assert not [s for t in range(40, 50) for s in h.on_frame("G2", float(t), noisy.integers(0, 255, (90, 160, 3), dtype=np.uint8))]
    d = HealthMonitor(drop_window_s=60)
    for t in range(0, 60):
        d.on_frame("G3", float(t), None)
        d.on_drop("G3", float(t) + 0.5)
    sig = d.on_frame("G3", 61.0, None)
    assert sig and sig[0].facts["check"] == "dropped_frames" and 0.45 < sig[0].facts["rate"] < 0.55
    assert HealthMonitor.offline("G4", 5.0, "cannot open").facts == {"check": "offline", "reason": "cannot open"}


# The engine.


def test_cooldown_once_per_subject_and_replay(tmp_path):
    ctx = _ctx(tmp_path)
    eng = _engine(ctx, [AlertRule(rule_id="falls", name="Falls", kind="anomaly", condition={}, cooldown_s=0),
                        AlertRule(rule_id="busy", name="Busy", kind="analytics", condition={"metric": "occupancy", "op": ">", "threshold": 2}, cooldown_s=120)])
    fall = Signal("anomaly", "G1", 100.0, "ev-1", "anomaly", {"event_kind": "fall", "outcome": "confirmed"}, ["ev-1", "t-1"])
    assert len(eng.signal(fall)) == 1 and eng.signal(fall) == [], "an event alerts once per rule"
    busy = lambda ts: Signal("analytics", "G1", ts, "G1:occupancy", "activity", {"metric": "occupancy", "value": 3})  # noqa: E731
    assert len(eng.signal(busy(0))) == 1 and eng.signal(busy(60)) == [] and len(eng.signal(busy(130))) == 1
    stored = ctx.store.query("alert")
    assert len(stored) == 3 and all(a["state"] == "raised" and a["site_id"] == "meva_a" for a in stored)
    a = next(x for x in stored if x["kind"] == "anomaly")
    assert a["refs"] == ["ev-1", "t-1"] and a["subject"] == "ev-1", "an alert carries the ids of what produced it"
    # The same footage played again by a new engine raises nothing twice.
    again = _engine(ctx, [])
    assert again.signal(fall) == [] and ctx.store.count("alert") == 3


def test_lifecycle_is_logged_and_a_false_alarm_becomes_feedback(tmp_path):
    ctx = _ctx(tmp_path)
    eng = _engine(ctx, [AlertRule(rule_id="falls", name="Falls", kind="anomaly", condition={}, cooldown_s=0)])
    a = eng.signal(Signal("anomaly", "G1", 5.0, "ev-1", "anomaly", {"event_kind": "fall", "outcome": "confirmed"}, ["ev-1"]))[0]
    b = eng.signal(Signal("anomaly", "G1", 9.0, "ev-2", "anomaly", {"event_kind": "fall", "outcome": "confirmed"}, ["ev-2"]))[0]
    eng.transition(a["alert_id"], "acknowledged", "opa01")
    done = eng.transition(a["alert_id"], "resolved", "opa01", "nurse attended")
    assert [h["state"] for h in done["history"]] == ["raised", "acknowledged", "resolved"] and done["history"][-1]["note"] == "nurse attended"
    with pytest.raises(AlertError, match="resolved"):
        eng.transition(a["alert_id"], "acknowledged", "opa01")
    eng.transition(b["alert_id"], "false_alarm", "opa02", "person sat down")
    fb = ctx.store.query("feedback")
    assert len(fb) == 1 and fb[0]["module"] == "anomaly" and fb[0]["refs"] == ["ev-2"] and fb[0]["note"] == "person sat down"
    steps = [(r["kind"], r["actor"]) for r in ctx.log.records() if r["kind"].startswith("alert_")]
    for step in [("alert_raised", "alerts"), ("alert_acknowledged", "opa01"), ("alert_resolved", "opa01"), ("alert_false_alarm", "opa02"), ("alert_feedback", "opa02")]:
        assert step in steps, step


# Delivery.


def test_recipients_by_role_and_severity(tmp_path):
    ctx = _ctx(tmp_path)
    A.create_user(ctx, "opa01", PASSWORD, ["operator"], on="meva_a")
    A.create_user(ctx, "sadm01", PASSWORD, ["site_admin"], on="meva_a")
    A.create_user(ctx, "opb01", PASSWORD, ["operator"], on="chirla_b")
    rule = AlertRule(name="r", kind="health", condition={"check": "offline"},
                     recipients=[{"role": "operator", "channels": ["web"]}, {"pseudonym": "sadm01", "channels": ["push"], "min_severity": "high"}])
    low = {"severity": "medium"}
    assert recipients(ctx, low, rule) == {"opa01": {"web"}, "sadm01": {"web"}}, "site_admin includes operator; another site's operator gets nothing"
    assert recipients(ctx, {"severity": "critical"}, rule) == {"opa01": {"web"}, "sadm01": {"web", "push"}}


def _alert():
    return {"alert_id": "al-1", "site_id": "meva_a", "rule_id": "r", "rule_name": "Camera offline", "kind": "health", "severity": "high",
            "camera_id": "G1", "location": "MUTC admin", "ts": 1520436000.0, "subject": "G1", "source": "health", "refs": [], "facts": {}}


def test_a_campus_push_carries_nothing_from_footage(tmp_path):
    msg = push_message(_ctx(tmp_path / "c", "campus"), _alert(), "tok")["message"]
    assert msg["notification"] == {"title": CAMPUS_TITLE, "body": CAMPUS_BODY}
    assert msg["data"] == {"alert_id": "al-1", "site_id": "meva_a"}
    public = push_message(_ctx(tmp_path / "p"), _alert(), "tok")["message"]
    assert "Camera offline" in public["notification"]["title"] and "MUTC admin" in public["notification"]["body"]
    for m in (msg, public):
        assert "image" not in str(m).lower()


def test_a_push_links_to_the_alert_only_through_an_https_address(tmp_path):
    # FCM refuses a web push link that is not absolute HTTPS, so a relative or plain HTTP link is left out.
    assert "webpush" not in push_message(_ctx(tmp_path / "a"), _alert(), "tok")["message"]
    assert "webpush" not in push_message(_ctx(tmp_path / "b", web_base_url="http://localhost:8000"), _alert(), "tok")["message"]
    link = push_message(_ctx(tmp_path / "c", web_base_url="https://example.test/"), _alert(), "tok")["message"]["webpush"]["fcm_options"]["link"]
    assert link == "https://example.test/monitor/alerts?site=meva_a&alert=al-1"


def test_campus_push_is_content_free_and_can_be_turned_off_and_dead_tokens_are_forgotten(tmp_path):
    sent = []
    sender = FcmSender("proj", post=lambda url, body, headers: sent.append(body) or (410 if body["message"]["token"] == "gone" else 200), token=lambda: "t")
    rule = AlertRule(name="r", kind="health", condition={"check": "offline"}, recipients=[{"pseudonym": "opa01", "channels": ["web", "push"]}])
    campus = _ctx(tmp_path / "c", "campus", push=True)
    register_token(campus, "opa01", "tok-1")
    assert Delivery(campus, sender).deliver(_alert(), rule)["push"] == ["opa01"]
    assert sent[-1]["message"]["notification"] == {"title": CAMPUS_TITLE, "body": CAMPUS_BODY}
    assert sent[-1]["message"]["data"] == {"alert_id": "al-1", "site_id": "meva_a"}, "nothing from footage leaves the lab"
    sent.clear()
    quiet = _ctx(tmp_path / "q", "campus", push=True, push_on_campus=False)
    register_token(quiet, "opa01", "tok-1")
    report = Delivery(quiet, sender).deliver(_alert(), rule)
    assert report["push"] == [] and "campus" in report["push_skipped"] and sent == []
    public = _ctx(tmp_path / "p", push=True)
    register_token(public, "opa01", "tok-1")
    register_token(public, "opa01", "gone")
    report = Delivery(public, sender).deliver(_alert(), rule)
    assert report == {"web": ["opa01"], "push": ["opa01"], "push_failed": 1}
    assert [t["token"] for t in public.store.query("push_token")] == ["tok-1"]
    assert sent[0]["message"]["data"]["alert_id"] == "al-1"


# The watchlist.


def test_watchlist_entries_need_a_reason_an_expiry_and_no_attire_and_every_change_is_logged(tmp_path):
    ctx = _ctx(tmp_path, watchlist_max_days=30)
    ctx.store.put("identity", "P5", {"global_id": "P5"})
    wl, now = Watchlist(ctx), time.time()
    with pytest.raises(KeyError):
        wl.add("P404", "seen near the store", now + 3600, "opa01")
    with pytest.raises(WatchlistError, match="future"):
        wl.add("P5", "seen near the store", now - 1, "opa01")
    with pytest.raises(WatchlistError, match="30 days"):
        wl.add("P5", "seen near the store", now + 31 * 86400, "opa01")
    with pytest.raises(WatchlistError, match="attire"):
        wl.add("P5", "wears a black abaya", now + 3600, "opa01")
    with pytest.raises(WatchlistError, match="at least 3"):
        wl.add("P5", "x", now + 3600, "opa01")
    e = wl.add("P5", "  reported   at the gate ", now + 3600, "opa01", via="photo")
    assert e.reason == "reported at the gate" and e.via == "photo" and wl.watched("P5")
    with pytest.raises(WatchlistError, match="already"):
        wl.add("P5", "again", now + 3600, "opa01")
    wl.update("P5", "opb02", expires_at=now + 7200)
    assert wl.get("P5").updated_by == "opb02" and not wl.watched("P5", now=now + 7201), "an expired entry no longer matches"
    assert wl.remove("P5", "opa01", note="resolved") and not wl.remove("P5", "opa01") and not wl.watched("P5")
    hist = wl.history("P5")
    assert [(h["kind"], h["actor"]) for h in hist] == [("watchlist_removed", "opa01"), ("watchlist_changed", "opb02"), ("watchlist_added", "opa01")]
    assert set(hist[1]["payload"]["changed"]) == {"expires_at"}


def test_a_watchlist_rule_alerts_on_listed_identities_only_while_their_entry_lasts(tmp_path):
    ctx = _ctx(tmp_path)
    for gid in ("P5", "P6"):
        ctx.store.put("identity", gid, {"global_id": gid})
    eng = _engine(ctx, [AlertRule(rule_id="wl", name="Watchlist", kind="identity", condition={"watchlist": True}, cooldown_s=0)])
    sight = lambda gid, ts, verdict="known": Signal("identity", "G1", ts, f"{gid}:t{ts}", "reid", {"global_id": gid, "verdict": verdict, "score": 0.9})  # noqa: E731
    assert eng.signal(sight("P5", 1)) == [], "nobody is listed yet"
    eng.watchlist.add("P5", "reported at the gate", time.time() + 3600, "opa01")
    raised = eng.signal(sight("P5", 2))
    assert len(raised) == 1 and raised[0]["facts"]["on_watchlist"] is True
    assert eng.signal(sight("P6", 3)) == [] and eng.signal(sight("P5", 4, "ambiguous")) == []
    eng.watchlist.remove("P5", "opa01")
    assert eng.signal(sight("P5", 5)) == [], "a removed entry stops alerting"


# The API, end to end on a site.


@pytest.fixture(scope="module")
def served(tmp_path_factory):
    from parallax.api.app import create_app

    root = tmp_path_factory.mktemp("alerts")
    vids = Path("data/demo/videos")
    if not (vids / "index.json").exists():
        from parallax.demo.synthetic import generate

        generate(vids)
    cfg = yaml.safe_load(Path("configs/sites/demo.yaml").read_text())
    cfg.pop("site", None)
    cfg.update(site_id="meva_a", data_class="public", strict_models=False, agent={"provider": "scripted", "fallback_provider": None},
               store={"url": f"sqlite:///{root}/p.db", "evidence_dir": str(root / "e"), "eventlog_path": str(root / "l.jsonl"), "artifacts_dir": str(root / "a")})
    cfg["reid"]["site_calibration"] = None
    cfg.setdefault("auth", {})["required"] = True
    # Pinned explicitly in the site file, but also cleared from the process environment below: a
    # real .env on this machine can set PARALLAX__ALERTS__PUSH / PARALLAX__ALERTS__FCM_PROJECT_ID
    # for actual deployment, parallax.cli.main loads it as a side effect of import, and
    # parallax.core.config._apply_env_overrides always lets an env var win over the site file. This
    # fixture must not depend on the ambient process environment to get "push is off" right.
    cfg["alerts"] = {**cfg.get("alerts", {}), "push": False, "fcm_project_id": ""}
    site = root / "meva_a.yaml"
    site.write_text(yaml.safe_dump(cfg))
    saved = {k: os.environ.pop(k, None) for k in ("PARALLAX__ALERTS__PUSH", "PARALLAX__ALERTS__FCM_PROJECT_ID")}
    try:
        ctx = Context.load(str(site))
    finally:
        for k, v in saved.items():
            if v is not None:
                os.environ[k] = v
    app = create_app(ctx, start_live=False)
    for name, roles in (("opa01", ["operator"]), ("viewa1", ["viewer"]), ("sadm01", ["site_admin"])):
        A.create_user(ctx, name, PASSWORD, roles, on="meva_a")
    client = TestClient(app)
    tokens = {n: client.post("/api/auth/login", json={"pseudonym": n, "password": PASSWORD}).json()["token"] for n in ("opa01", "viewa1", "sadm01")}
    return client, tokens, ctx


def _call(served, who, method, path, **kw):
    client, tokens, _ = served
    return client.request(method, path, headers={"Authorization": f"Bearer {tokens[who]}"}, **kw)


def test_only_site_administrators_edit_rules_and_attire_is_refused(served):
    assert _call(served, "opa01", "GET", "/api/alert-rules").status_code == 403
    assert _call(served, "opa01", "POST", "/api/alerts/test-signal", json={"kind": "health"}).status_code == 403
    r = _call(served, "sadm01", "POST", "/api/alert-rules", json={"name": "Watch", "kind": "identity", "condition": {"identities": ["P1"], "head_covering": "scarf"}})
    assert r.status_code == 400 and "attire" in r.json()["detail"]
    assert {x["rule_id"] for x in _call(served, "sadm01", "GET", "/api/alert-rules").json()} >= {"default-anomaly", "default-offline", "default-frozen"}


def test_each_kind_fires_from_a_scripted_signal_and_the_lifecycle_is_logged(served):
    """The P1 acceptance on the web side: every kind raises an alert through the engine, the alert
    centre lists it, and each lifecycle step is in the event log with who did it."""
    rules = [
        {"rule_id": "t-anomaly", "name": "Falls", "kind": "anomaly", "condition": {"event_kinds": ["fall"]}},
        {"rule_id": "t-identity", "name": "Watchlist", "kind": "identity", "condition": {"identities": ["P17"]}},
        {"rule_id": "t-movement", "name": "Gate", "kind": "movement", "condition": {"camera_id": "cam01", "type": "zone_entry"}},
        {"rule_id": "t-analytics", "name": "Crowd", "kind": "analytics", "condition": {"metric": "occupancy", "op": ">", "threshold": 10}},
        {"rule_id": "t-health", "name": "Dropped frames", "kind": "health", "condition": {"check": "dropped_frames", "max_drop_rate": 0.1}},
    ]
    for r in rules:
        assert _call(served, "sadm01", "POST", "/api/alert-rules", json=r).status_code == 200
    signals = [
        {"kind": "anomaly", "camera_id": "cam01", "subject": "ev-9", "facts": {"event_kind": "fall", "outcome": "confirmed"}, "refs": ["ev-9"]},
        {"kind": "identity", "camera_id": "cam02", "subject": "P17:t", "facts": {"global_id": "P17", "verdict": "known", "score": 0.9, "route": "face"}},
        {"kind": "movement", "camera_id": "cam01", "subject": "cam01:4", "facts": {"rule_id": "t-movement", "type": "zone_entry"}},
        {"kind": "analytics", "camera_id": "cam03", "subject": "cam03:occupancy", "facts": {"metric": "occupancy", "value": 12}},
        {"kind": "health", "camera_id": "cam02", "subject": "cam02", "facts": {"check": "dropped_frames", "rate": 0.3}},
    ]
    ids = {}
    for i, s in enumerate(signals):
        out = _call(served, "sadm01", "POST", "/api/alerts/test-signal", json={**s, "ts": 1000.0 + i}).json()
        # The site's own rule fires (a confirmed fall also meets the default anomaly rule).
        mine = [a for a in out["raised"] if a["rule_id"] == f"t-{s['kind']}"]
        assert len(mine) == 1, s["kind"]
        ids[s["kind"]] = mine[0]["alert_id"]
    listed = _call(served, "viewa1", "GET", "/api/alerts").json()
    assert set(ids.values()) <= {a["alert_id"] for a in listed}, "a viewer reads the alert centre"
    assert _call(served, "viewa1", "POST", f"/api/alerts/{ids['health']}/acknowledge").status_code == 403
    assert _call(served, "opa01", "POST", f"/api/alerts/{ids['health']}/acknowledge").json()["state"] == "acknowledged"
    assert _call(served, "opa01", "POST", f"/api/alerts/{ids['health']}/resolve", json={"note": "restarted"}).json()["state"] == "resolved"
    assert _call(served, "opa01", "POST", f"/api/alerts/{ids['health']}/resolve").status_code == 409
    assert _call(served, "opa01", "POST", f"/api/alerts/{ids['anomaly']}/false-alarm", json={"note": "sitting"}).json()["state"] == "false_alarm"
    detail = _call(served, "opa01", "GET", f"/api/alerts/{ids['health']}").json()
    assert [(x["kind"], x["actor"]) for x in detail["log"]] == [("alert_raised", "alerts"), ("alert_delivered", "alerts"),
                                                                ("alert_acknowledged", "opa01"), ("alert_resolved", "opa01")]
    summary = _call(served, "opa01", "GET", "/api/alerts/summary").json()
    assert summary["by_state"]["resolved"] >= 1 and summary["by_state"]["false_alarm"] >= 1
    assert _call(served, "viewa1", "POST", "/api/alerts/push-tokens", json={"token": "device-1"}).status_code == 200


def test_operators_keep_the_watchlist_viewers_cannot_see_it(served):
    _, _, ctx = served
    ctx.store.put("identity", "P41", {"global_id": "P41"})
    later = time.time() + 7 * 86400
    assert _call(served, "viewa1", "GET", "/api/watchlist").status_code == 403, "who is watched is hidden from viewers"
    assert _call(served, "viewa1", "POST", "/api/watchlist", json={"global_id": "P41", "reason": "reported", "expires_at": later}).status_code == 403
    r = _call(served, "opa01", "POST", "/api/watchlist", json={"global_id": "P41", "reason": "wears a red hijab", "expires_at": later})
    assert r.status_code == 400 and "attire" in r.json()["detail"]
    assert _call(served, "opa01", "POST", "/api/watchlist", json={"global_id": "P999", "reason": "reported", "expires_at": later}).status_code == 404
    assert _call(served, "opa01", "POST", "/api/watchlist", json={"global_id": "P41", "reason": "reported"}).status_code == 400
    added = _call(served, "opa01", "POST", "/api/watchlist", json={"global_id": "P41", "reason": "reported at the gate", "expires_at": later, "via": "photo"})
    assert added.status_code == 200 and added.json()["added_by"] == "opa01"
    listing = _call(served, "opa01", "GET", "/api/watchlist").json()
    assert [(e["global_id"], e["active"]) for e in listing["entries"]] == [("P41", True)] and listing["max_days"] == 90
    assert {"rule_id": "default-watchlist", "name": "Watchlist sightings"} in listing["rules"]
    assert _call(served, "opa01", "PUT", "/api/watchlist/P41", json={"reason": "reported twice at the gate"}).json()["reason"] == "reported twice at the gate"
    assert _call(served, "opa01", "DELETE", "/api/watchlist/P41", params={"note": "resolved"}).json() == {"removed": "P41"}
    assert _call(served, "opa01", "DELETE", "/api/watchlist/P41").status_code == 404
    hist = _call(served, "opa01", "GET", "/api/watchlist/history", params={"global_id": "P41"}).json()
    assert [h["kind"] for h in hist] == ["watchlist_removed", "watchlist_changed", "watchlist_added"] and {h["actor"] for h in hist} == {"opa01"}


def test_a_person_narrows_which_alerts_reach_them(tmp_path):
    from parallax.alerts.delivery import save_preference

    ctx = _ctx(tmp_path)
    A.create_user(ctx, "opa01", PASSWORD, ["operator"], on="meva_a")
    rule = AlertRule(name="r", kind="health", condition={"check": "offline"}, recipients=[{"role": "operator", "channels": ["web", "push"]}])
    assert recipients(ctx, {"kind": "health", "severity": "medium"}, rule) == {"opa01": {"web", "push"}}, "no choice made: every alert a rule sends"
    save_preference(ctx, "opa01", ["anomaly", "health"], "high")
    assert recipients(ctx, {"kind": "health", "severity": "medium"}, rule) == {}, "below the chosen severity"
    assert recipients(ctx, {"kind": "health", "severity": "critical"}, rule) == {"opa01": {"web", "push"}}
    save_preference(ctx, "opa01", ["anomaly"], "info")
    assert recipients(ctx, {"kind": "health", "severity": "critical"}, rule) == {}, "a kind left out"
    with pytest.raises(ValueError):
        save_preference(ctx, "opa01", ["attire"], "info")
    assert [r["kind"] for r in ctx.log.records(kind="notify_pref_saved")] == ["notify_pref_saved"] * 2


def test_notifications_screen_lists_only_your_devices_and_removes_only_yours(served):
    assert _call(served, "viewa1", "POST", "/api/alerts/push-tokens", json={"token": "viewer-phone"}).status_code == 200
    assert _call(served, "opa01", "POST", "/api/alerts/push-tokens", json={"token": "operator-phone"}).status_code == 200
    mine = _call(served, "viewa1", "GET", "/api/alerts/my-notifications").json()
    assert mine["push"]["available"] is False and "push" in mine["push"]["reason"]
    assert all("token" not in d for d in mine["devices"]), "the device token itself is never sent back"
    ids = {d["token_id"] for d in mine["devices"]}
    other = _call(served, "opa01", "GET", "/api/alerts/my-notifications").json()["devices"]
    assert not ids & {d["token_id"] for d in other}
    assert _call(served, "viewa1", "DELETE", f"/api/alerts/push-tokens/{other[0]['token_id']}").status_code == 404, "not your device"
    assert _call(served, "viewa1", "PUT", "/api/alerts/my-notifications", json={"kinds": ["anomaly"], "min_severity": "high"}).status_code == 200
    assert _call(served, "viewa1", "GET", "/api/alerts/my-notifications").json()["preference"]["kinds"] == ["anomaly"]
    for tid in ids:
        assert _call(served, "viewa1", "DELETE", f"/api/alerts/push-tokens/{tid}").json() == {"removed": tid}


def test_site_data_and_audit_screens_are_for_site_administrators_and_read_only(served):
    for path in ("/api/admin/site", "/api/admin/data", "/api/admin/audit"):
        assert _call(served, "opa01", "GET", path).status_code == 403, path
    site = _call(served, "sadm01", "GET", "/api/admin/site").json()
    assert site["site"] == "meva_a" and site["data_class"] == "public" and site["cameras"]
    assert {"camera_id", "recordings", "source"} <= set(site["cameras"][0])
    data = _call(served, "sadm01", "GET", "/api/admin/data").json()
    assert data["recordings"]["files"] >= 1 and isinstance(data["kaggle_runs"], list)
    assert "parallax:" not in json.dumps(data["store"]), "the store address and its credentials are not shown"
    audit = _call(served, "sadm01", "GET", "/api/admin/audit").json()
    kinds = {r["kind"] for r in audit["records"]}
    assert "auth.sign_in" in kinds and not kinds & {"reid_verdict", "alert_raised", "module_loaded"}, "people's actions only"
    seqs = [r["seq"] for r in audit["records"]]
    assert seqs == sorted(seqs, reverse=True), "newest first"
    signins = _call(served, "sadm01", "GET", "/api/admin/audit", params={"group": "sign_in", "q": "viewa1"}).json()["records"]
    assert signins and all(r["group"] == "sign_in" and "viewa1" in json.dumps(r) for r in signins)
    assert _call(served, "sadm01", "POST", "/api/admin/audit").status_code == 405


def test_a_campus_site_shows_no_recording_or_cache_names(tmp_path):
    from parallax.api.admin_routes import data_details, site_details

    ctx = Context.from_settings(Settings(site="campus_x", data_class="campus",
                                         cameras=[{"camera_id": "c1", "name": "Gate", "location": "gate", "source": str(tmp_path / "secret_name.mp4")}],
                                         perception={"cache": str(tmp_path / "secret_cache.pkl")},
                                         store={"url": f"sqlite:///{tmp_path}/p.db", "evidence_dir": str(tmp_path / "e"),
                                                "eventlog_path": str(tmp_path / "l.jsonl"), "artifacts_dir": str(tmp_path / "a")}))
    text = json.dumps(site_details(ctx)) + json.dumps(data_details(ctx, tmp_path / "no_runs"))
    assert "secret_name" not in text and "secret_cache" not in text


def test_an_annotator_may_open_their_own_notification_choice():
    from parallax.api.auth import allowed_roles, permitted

    roles = allowed_roles("/api/alerts/my-notifications", "GET")
    assert permitted(["annotator"], roles, "/api/alerts/my-notifications", "GET")
    assert permitted(["adjudicator"], roles, "/api/alerts/my-notifications", "PUT")


def test_frozen_check_survives_encoding_and_spares_a_quiet_live_scene(tmp_path):
    """A frozen feed that went through H.264 still decodes to one repeated picture and is flagged;
    a quiet live scene whose thumbnail changes by about 0.1 grey levels a second, as quiet scenes do
    in compressed campus-like video, is not."""
    import cv2

    from tests.gt_video import make_video

    path = make_video(tmp_path / "frozen.mp4", [("frozen", 40)])
    cap = cv2.VideoCapture(str(path))
    h = HealthMonitor(check_every_s=1.0)
    out, i = [], 0
    while True:
        ok, img = cap.read()
        if not ok:
            break
        out += h.on_frame("F", i / 5.0, img)
        i += 1
    assert out and out[-1].facts["seconds"] >= 30
    quiet = HealthMonitor(check_every_s=1.0)
    base = np.full((90, 160, 3), 100, np.uint8)
    sig = []
    for t in range(40):
        img = base.copy()
        img[:9, :16] = 100 + (t % 2) * 6  # one corner flickers, a mean thumbnail change of about 0.06
        sig += quiet.on_frame("Q", float(t), img)
    assert sig == []


def test_the_live_wall_and_the_alert_centre_agree_on_who_took_an_event(served):
    _, _, ctx = served
    from parallax.alerts.engine import AlertEngine, Signal

    engine = AlertEngine(ctx, deliver=lambda a, r: {})
    for eid in ("ev-take-1", "ev-take-2"):
        ctx.store.put("event", eid, {"event_id": eid, "kind": "fall", "camera_id": "G340", "ts_start": 50.0, "status": "confirmed", "payload": {}},
                      camera_id="G340", ts=50.0, status="confirmed")
    alerts = {eid: engine.signal(Signal("anomaly", "G340", 50.0, eid, "anomaly", {"event_kind": "fall", "outcome": "confirmed", "score": 0.9}, [eid]))[0]["alert_id"]
              for eid in ("ev-take-1", "ev-take-2")}

    # Taken on the live wall: the name in the request body is ignored, the signed in person counts.
    assert _call(served, "opa01", "POST", "/api/events/ev-take-1/ack", json={"operator": "someone"}).json()["payload"]["acked_by"] == "opa01"
    a = _call(served, "opa01", "GET", f"/api/alerts/{alerts['ev-take-1']}").json()["alert"]
    assert a["state"] == "acknowledged" and a["history"][-1]["by"] == "opa01"

    # Taken on the alert centre: the event is no longer waiting on the live wall.
    assert _call(served, "opa01", "POST", f"/api/alerts/{alerts['ev-take-2']}/acknowledge", json={}).status_code == 200
    assert ctx.store.get("event", "ev-take-2")["payload"]["acked_by"] == "opa01"
    assert _call(served, "viewa1", "POST", f"/api/alerts/{alerts['ev-take-2']}/resolve", json={}).status_code == 403


def test_an_alert_names_the_model_that_closed_its_case(served):
    _, _, ctx = served
    from parallax.alerts.engine import AlertEngine, Signal

    ctx.store.put("case", "case-dec", {"case_id": "case-dec", "event_id": "ev-dec", "model": "scripted-offline-planner", "verdict": "abnormal"}, ts=60.0)
    ctx.store.put("event", "ev-dec", {"event_id": "ev-dec", "kind": "fall", "camera_id": "G340", "ts_start": 60.0, "status": "confirmed", "payload": {"case_id": "case-dec"}},
                  camera_id="G340", ts=60.0, status="confirmed")
    AlertEngine(ctx, deliver=lambda a, r: {}).signal(Signal("anomaly", "G340", 60.0, "ev-dec", "anomaly", {"event_kind": "fall", "outcome": "abnormal", "score": 0.9}, ["ev-dec"]))
    rows = {a["subject"]: a for a in _call(served, "viewa1", "GET", "/api/alerts?kind=anomaly").json()}
    assert rows["ev-dec"]["decided_by"] == "scripted-offline-planner"
    assert "decided_by" not in ctx.store.get("alert", rows["ev-dec"]["alert_id"])
