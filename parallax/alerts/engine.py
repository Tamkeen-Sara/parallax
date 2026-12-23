"""The alert engine: one place that turns module outputs into alerts by the site's rules.

Modules do not alert. They, and the two monitors below, produce ``Signal`` records: an anomaly
event and its outcome, a Module 2 identity decision, a movement in a zone, a measured value, the
state of a camera. The engine evaluates the enabled rules of the signal's kind, applies each
rule's cooldown on footage time, and raises an alert: a document in the store (kind ``alert``), a
record in the event log, and a delivery to the rule's recipients (``parallax.alerts.delivery``).

Lifecycle: ``raised``, then ``acknowledged``, then ``resolved`` or ``false_alarm`` (a raised alert
may also be resolved or marked a false alarm directly). Every step is logged with who and when. A
false alarm stores a ``feedback`` document with the alert's evidence for the module that produced
the signal, so it can be reviewed and used as a hard negative.

An alert never carries pixels: only ids, kinds, times, scores and the rule's own text.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

import cv2
import numpy as np

from parallax.alerts.rules import SEVERITY_ORDER, AlertRule, RuleBook
from parallax.alerts.watchlist import Watchlist
from parallax.core.ids import stable_id
from parallax.core.sitetime import local

STATES = ("raised", "acknowledged", "resolved", "false_alarm")
NEXT_STATES = {"raised": ("acknowledged", "resolved", "false_alarm"), "acknowledged": ("resolved", "false_alarm")}


class AlertError(ValueError):
    """A lifecycle step that is not allowed; the message says why."""


@dataclass
class Signal:
    kind: str
    camera_id: Optional[str]
    ts: float  # footage time
    subject: str  # what the signal is about: an event id, a global id, a track, a metric, a camera
    source: str  # the module or monitor that produced it
    facts: dict[str, Any] = field(default_factory=dict)
    refs: list[str] = field(default_factory=list)  # ids of what produced it (events, tracklets)


def _compare(value: float, op: str, threshold: float) -> bool:
    return {">": value > threshold, ">=": value >= threshold, "<": value < threshold, "<=": value <= threshold}[op]


def matches(rule: AlertRule, sig: Signal) -> bool:
    """Whether a signal meets a rule's condition. Pure, so it is tested on its own."""
    c = rule.condition
    if c.get("camera_id") and sig.camera_id != c["camera_id"]:
        return False
    f = sig.facts
    if rule.kind == "anomaly":
        kinds = c.get("event_kinds") or []
        statuses = c.get("statuses") or ["confirmed", "abnormal"]
        return (not kinds or f.get("event_kind") in kinds) and f.get("outcome") in statuses and float(f.get("score", 0)) >= float(c.get("min_score", 0))
    if rule.kind == "identity":
        routes = c.get("routes") or []
        listed = f.get("global_id") in (c.get("identities") or []) or (c.get("watchlist") is True and f.get("on_watchlist") is True)
        return (f.get("verdict") == "known" and listed and (not routes or f.get("route") in routes)
                and float(f.get("score", 0)) >= float(c.get("min_score", 0)))
    if rule.kind == "movement":
        return f.get("rule_id") == rule.rule_id
    if rule.kind == "analytics":
        return f.get("metric") == c["metric"] and _compare(float(f.get("value", 0)), c["op"], float(c["threshold"]))
    if rule.kind == "health":
        if f.get("check") != c["check"]:
            return False
        if c["check"] == "frozen":
            return float(f.get("seconds", 0)) >= float(c.get("after_s", 30))
        if c["check"] == "dropped_frames":
            return float(f.get("rate", 0)) > float(c.get("max_drop_rate", 0.2))
        return True
    return False


class AlertEngine:
    def __init__(self, ctx: Any, rules: Optional[RuleBook] = None, deliver: Optional[Callable[[dict[str, Any], AlertRule], dict[str, Any]]] = None,
                 location_of: Optional[Callable[[Optional[str]], str]] = None):
        from parallax.alerts.delivery import Delivery

        self.ctx = ctx
        self.rules = rules or RuleBook(ctx)
        self.deliver = deliver or Delivery(ctx).deliver
        self.location_of = location_of or (lambda cam: cam or "")
        self.last_fired: dict[tuple[str, Optional[str], str], float] = {}
        self.watchlist = Watchlist(ctx)

    def signal(self, sig: Signal) -> list[dict[str, Any]]:
        raised = []
        if sig.kind == "identity":
            # Whether the identity is watched is decided now, so the alert records it as it was.
            sig.facts["on_watchlist"] = self.watchlist.watched(sig.facts.get("global_id"))
        for rule in self.rules.enabled(sig.kind):
            if not matches(rule, sig):
                continue
            key = (rule.rule_id, sig.camera_id, sig.subject)
            last = self.last_fired.get(key)
            if last is not None and (rule.cooldown_s <= 0 or sig.ts - last < rule.cooldown_s):
                # A cooldown of 0 means once per subject (an anomaly event alerts once per rule).
                continue
            alert = self._raise(rule, sig)
            self.last_fired[key] = sig.ts
            if alert is not None:
                raised.append(alert)
        return raised

    def _raise(self, rule: AlertRule, sig: Signal) -> Optional[dict[str, Any]]:
        alert_id = stable_id("al", rule.rule_id, sig.camera_id, sig.subject, float(sig.ts))
        if self.ctx.store.get("alert", alert_id) is not None:
            return None  # the same footage played again
        now = time.time()
        alert = {
            "alert_id": alert_id, "site_id": self.ctx.settings.site, "rule_id": rule.rule_id, "rule_name": rule.name,
            "kind": rule.kind, "severity": _severity(rule, sig), "camera_id": sig.camera_id, "location": self.location_of(sig.camera_id),
            "ts": sig.ts, "subject": sig.subject, "source": sig.source, "refs": list(sig.refs), "facts": sig.facts,
            "state": "raised", "history": [{"state": "raised", "by": "engine", "at": now}],
        }
        self._save(alert)
        self.ctx.log.append("alert_raised", "alerts", {k: alert[k] for k in ("alert_id", "rule_id", "kind", "severity", "camera_id", "ts", "subject", "source", "refs")})
        self.ctx.bus.publish("alert_raised", alert)
        try:
            alert["delivery"] = self.deliver(alert, rule)
        except Exception as e:  # delivery must never stop the pipeline; the failure is logged
            self.ctx.log.append("alert_delivery_failed", "alerts", {"alert_id": alert_id, "error": str(e)})
            alert["delivery"] = {"error": str(e)}
        self._save(alert)
        return alert

    def _save(self, alert: dict[str, Any]) -> None:
        self.ctx.store.put("alert", alert["alert_id"], alert, camera_id=alert["camera_id"], ts=alert["ts"], status=alert["state"])

    def transition(self, alert_id: str, to: str, who: str, note: str = "") -> dict[str, Any]:
        alert = self.ctx.store.get("alert", alert_id)
        if alert is None:
            raise KeyError(alert_id)
        if to not in NEXT_STATES.get(alert["state"], ()):
            raise AlertError(f"An alert that is {alert['state'].replace('_', ' ')} cannot become {to.replace('_', ' ')}.")
        now = time.time()
        alert["state"] = to
        alert["history"].append({"state": to, "by": who, "at": now, **({"note": note} if note else {})})
        self._save(alert)
        self.ctx.log.append(f"alert_{to}", who, {"alert_id": alert_id, "rule_id": alert["rule_id"], "at": now, "note": note})
        if to == "false_alarm":
            fb = {"feedback_id": stable_id("fb", alert_id), "alert_id": alert_id, "module": alert["source"], "kind": alert["kind"],
                  "camera_id": alert["camera_id"], "ts": alert["ts"], "subject": alert["subject"], "refs": alert["refs"],
                  "facts": alert["facts"], "note": note, "by": who, "at": now}
            self.ctx.store.put("feedback", fb["feedback_id"], fb, camera_id=alert["camera_id"], ts=alert["ts"], status=alert["source"])
            self.ctx.log.append("alert_feedback", who, {"feedback_id": fb["feedback_id"], "alert_id": alert_id, "module": alert["source"]})
        self.ctx.bus.publish("alert_update", alert)
        return alert


def _foot(bbox: list[float]) -> tuple[float, float]:
    x1, _, x2, y2 = bbox[:4]
    return (x1 + x2) / 2.0, y2


def _inside(pt: tuple[float, float], zone: list[list[float]]) -> bool:
    if not zone:
        return True
    return cv2.pointPolygonTest(np.asarray(zone, np.float32), (float(pt[0]), float(pt[1])), False) >= 0


def _in_hours(ts: float, hours: list[float]) -> bool:
    t = local(ts)
    h = t.hour + t.minute / 60.0
    start, end = float(hours[0]), float(hours[1])
    return start <= h < end if start <= end else (h >= start or h < end)


class MovementMonitor:
    """Follows tracked people through the zones of the site's movement rules, one camera frame at a
    time, and emits a movement signal when a rule's pattern happens (its id is in the signal)."""

    def __init__(self, rules: RuleBook, track_ttl_s: float = 10.0):
        self.rules = rules
        self.ttl = track_ttl_s
        self.state: dict[tuple[str, str, int], dict[str, Any]] = {}

    def on_frame(self, camera_id: str, ts: float, people: list[tuple[int, list[float]]]) -> list[Signal]:
        out: list[Signal] = []
        rules = [r for r in self.rules.enabled("movement") if r.condition["camera_id"] == camera_id]
        for rule in rules:
            c = rule.condition
            for track, bbox in people:
                pt = _foot(bbox)
                key = (rule.rule_id, camera_id, track)
                st = self.state.get(key)
                inside = _inside(pt, c.get("zone") or [])
                if not inside:
                    self.state[key] = {"inside": False, "seen": ts}
                    continue
                if st is None or not st.get("inside"):
                    st = self.state[key] = {"inside": True, "since": ts, "start": pt, "seen": ts, "fired": False}
                    if c["type"] == "zone_entry":
                        out.append(self._signal(rule, camera_id, ts, track, {"type": "zone_entry"}))
                st["seen"] = ts
                if c["type"] == "loitering" and not st["fired"] and ts - st["since"] >= float(c["dwell_s"]):
                    st["fired"] = True
                    out.append(self._signal(rule, camera_id, ts, track, {"type": "loitering", "dwell_s": round(ts - st["since"], 1)}))
                elif c["type"] == "wrong_way" and not st["fired"]:
                    d = np.asarray(c["direction"], float)
                    d = d / max(np.linalg.norm(d), 1e-9)
                    travel = float(np.dot(np.subtract(pt, st["start"]), d))
                    if travel <= -float(c.get("min_travel_px", 40)):
                        st["fired"] = True
                        out.append(self._signal(rule, camera_id, ts, track, {"type": "wrong_way", "travel_px": round(travel, 1)}))
                elif c["type"] == "after_hours" and not st["fired"] and not _in_hours(ts, c["hours"]):
                    st["fired"] = True
                    out.append(self._signal(rule, camera_id, ts, track, {"type": "after_hours", "hours": c["hours"]}))
        for key in [k for k, v in self.state.items() if k[1] == camera_id and ts - v["seen"] > self.ttl]:
            del self.state[key]
        return out

    @staticmethod
    def _signal(rule: AlertRule, camera_id: str, ts: float, track: int, facts: dict[str, Any]) -> Signal:
        return Signal("movement", camera_id, ts, f"{camera_id}:{track}", "movement", {"rule_id": rule.rule_id, "local_track_id": track, **facts})


class HealthMonitor:
    """The state of each camera from the frames that reach the pipeline: a picture that stops
    changing (frozen), a feed that cannot be read (offline) and frames dropped to keep up.

    Frozen means the camera keeps sending the same picture, not a quiet scene: a small grey
    thumbnail is compared once per ``check_every_s``, and only a mean change below
    ``still_threshold`` grey levels counts as still. A frozen feed repeats one decoded picture, so
    its change is close to zero. A quiet live scene in compressed video changes far less than
    sensor noise would suggest: on the 12 cameras of MEVA site A, 48 percent of seconds changed by
    less than 0.25 grey levels, and the smallest change in 7,180 seconds was 0.023. The default of
    0.01 sits below every live second measured there.
    """

    def __init__(self, check_every_s: float = 1.0, still_threshold: float = 0.01, drop_window_s: float = 60.0):
        self.every = check_every_s
        self.still = still_threshold
        self.drop_window = drop_window_s
        self.cams: dict[str, dict[str, Any]] = {}

    def on_frame(self, camera_id: str, ts: float, image: Optional[np.ndarray]) -> list[Signal]:
        st = self.cams.setdefault(camera_id, {"checked": None, "thumb": None, "still_since": None, "kept": 0, "dropped": 0, "window": ts})
        st["kept"] += 1
        out = self._drops(camera_id, ts, st)
        if image is None or (st["checked"] is not None and ts - st["checked"] < self.every):
            return out
        st["checked"] = ts
        thumb = cv2.resize(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image, (32, 18), interpolation=cv2.INTER_AREA).astype(np.float32)
        if st["thumb"] is not None and float(np.abs(thumb - st["thumb"]).mean()) < self.still:
            st["still_since"] = st["still_since"] if st["still_since"] is not None else ts - self.every
            out.append(Signal("health", camera_id, ts, camera_id, "health", {"check": "frozen", "seconds": round(ts - st["still_since"], 1)}))
        else:
            st["still_since"] = None
        st["thumb"] = thumb
        return out

    def on_drop(self, camera_id: str, ts: float) -> list[Signal]:
        st = self.cams.setdefault(camera_id, {"checked": None, "thumb": None, "still_since": None, "kept": 0, "dropped": 0, "window": ts})
        st["dropped"] += 1
        return self._drops(camera_id, ts, st)

    def _drops(self, camera_id: str, ts: float, st: dict[str, Any]) -> list[Signal]:
        if ts - st["window"] < self.drop_window:
            return []
        total = st["kept"] + st["dropped"]
        rate = st["dropped"] / total if total else 0.0
        st.update(kept=0, dropped=0, window=ts)
        return [Signal("health", camera_id, ts, camera_id, "health", {"check": "dropped_frames", "rate": round(rate, 3)})] if rate > 0 else []

    @staticmethod
    def offline(camera_id: str, ts: float, reason: str) -> Signal:
        return Signal("health", camera_id, ts, camera_id, "health", {"check": "offline", "reason": reason})


def _severity(rule: AlertRule, sig: Signal) -> str:
    """The alert's severity: the rule's, or for an anomaly rule with ``use_event_severity`` the
    event's own (a phone in class stays low while a confirmed fall is critical)."""
    if rule.kind == "anomaly" and rule.condition.get("use_event_severity") and sig.facts.get("event_severity") in SEVERITY_ORDER:
        return str(sig.facts["event_severity"])
    return rule.severity.value


def severity_at_least(severity: str, minimum: str) -> bool:
    return SEVERITY_ORDER.get(severity, 0) >= SEVERITY_ORDER.get(minimum, 0)
