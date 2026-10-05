"""Module 1 runtime: Tier 1 flags and Tier 2 second looks.

Module 1's models are trained by its owner in a separate notebook and arrive as bundles
(``anomaly/fall``, ``anomaly/aggression``). This runtime is the integration point: it computes
the cheap Tier 1 checks on every frame, schedules a Tier 2 second look on flagged moments only,
and exposes "what is it" and "how urgent" as tools for the orchestrator.

Tier 1 without a bundle:
- Fall: a person whose torso turns towards horizontal or whose box becomes wider than tall,
  shortly after being upright.
- Abandoned object (the track rule): a carried object that stays still for longer than
  ``abandoned_seconds`` while the person nearest to it when it appeared has moved away.

Tier 2 uses the ``anomaly/fall`` bundle when one is registered. A bundle may ship its own feature
extractor as ``features.py`` with ``extract(keypoints, boxes, fps) -> np.ndarray``, so the module
owner's feature recipe travels with the weights and nothing has to be re-implemented here.
"""

from __future__ import annotations

import importlib.util
import json
import math
import uuid
from collections import defaultdict, deque
from pathlib import Path
from typing import Any, Callable, Optional

import numpy as np

from parallax.core.schemas import Event, EventStatus, Severity
from parallax.modules.base import FrameContext, Module, ToolSpec

LSH, RSH, LHIP, RHIP, LANK, RANK = 5, 6, 11, 12, 15, 16


def torso_angle(k: Optional[np.ndarray]) -> Optional[float]:
    """Angle of the shoulder-to-hip line from vertical, in degrees. None without keypoints."""
    if k is None:
        return None
    sh = (k[LSH, :2] + k[RSH, :2]) / 2
    hp = (k[LHIP, :2] + k[RHIP, :2]) / 2
    v = hp - sh
    if np.linalg.norm(v) < 1e-3:
        return None
    return float(math.degrees(math.atan2(abs(v[0]), abs(v[1]) + 1e-6)))


def pose_window_v1(kps: list[Optional[np.ndarray]], boxes: list[list[float]], fps: float) -> np.ndarray:
    """Default fall feature recipe: posture and motion statistics over a short window."""
    ang = np.array([a for a in (torso_angle(k) for k in kps) if a is not None] or [0.0])
    b = np.array(boxes, np.float32)
    aspect = (b[:, 2] - b[:, 0]) / np.maximum(1.0, b[:, 3] - b[:, 1])
    cy = (b[:, 1] + b[:, 3]) / 2
    h0 = max(1.0, float(np.median(b[:, 3] - b[:, 1])))
    vy = np.diff(cy) * fps / h0 if len(cy) > 1 else np.zeros(1)
    return np.array([ang.mean(), ang.max(), ang[-1], aspect.mean(), aspect.max(), aspect[-1], vy.max(initial=0), vy.mean() if len(vy) else 0, float(len(b)) / max(1.0, fps)], np.float32)


class FallSpecialist:
    """Tier 2 fall classifier: a registered bundle, or a transparent rule when none exists."""

    def __init__(self, bundle_dir: Optional[Path]):
        self.bundle_dir = bundle_dir
        self.model = None
        self.extract: Callable = pose_window_v1
        self.threshold = 0.5
        self.name = "rule:fall-persistence"
        if bundle_dir is None:
            return
        m = json.loads((bundle_dir / "manifest.json").read_text())
        cal_p = bundle_dir / "calibration.json"
        cal = json.loads(cal_p.read_text()) if cal_p.exists() else {}
        self.threshold = float(cal.get("threshold", 0.5))
        feat_py = bundle_dir / "features.py"
        if feat_py.exists():
            spec = importlib.util.spec_from_file_location("bundle_features", feat_py)
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)  # type: ignore[union-attr]
            self.extract = mod.extract
        if m["framework"] == "sklearn":
            import joblib

            f = next(k for k in m["files"] if k.endswith((".joblib", ".pkl")))
            self.model = ("sklearn", joblib.load(bundle_dir / f))
        elif m["framework"] == "onnx":
            import onnxruntime as ort

            f = next(k for k in m["files"] if k.endswith(".onnx"))
            self.model = ("onnx", ort.InferenceSession(str(bundle_dir / f), providers=ort.get_available_providers()))
        self.name = f"bundle:{m['name']}@{m['version']}"

    def probability(self, kps: list[Optional[np.ndarray]], boxes: list[list[float]], fps: float) -> tuple[float, dict[str, Any]]:
        feats = self.extract(kps, boxes, fps)
        if self.model is None:
            ang_last, aspect_last, vy_max, dur = feats[2], feats[5], feats[6], feats[8]
            lying = min(1.0, max(0.0, (ang_last - 45) / 35)) * 0.6 + min(1.0, max(0.0, (aspect_last - 1.0) / 0.6)) * 0.4
            sudden = min(1.0, max(0.0, vy_max / 1.2))
            p = float(0.75 * lying + 0.25 * sudden)
            return p, {"torso_angle_deg": round(float(ang_last), 1), "aspect": round(float(aspect_last), 2), "drop_speed": round(float(vy_max), 2), "window_s": round(float(dur), 1)}
        kind, model = self.model
        x = np.asarray(feats, np.float32)[None]
        if kind == "sklearn":
            p = float(model.predict_proba(x)[0, 1])
        else:
            out = model.run(None, {model.get_inputs()[0].name: x})
            arr = np.asarray(out[-1]).ravel()
            p = float(arr[-1]) if arr.size else 0.0
        return p, {"features": [round(float(v), 3) for v in np.ravel(feats)[:12]]}


class AnomalyModule(Module):
    name = "anomaly"

    def load(self, ctx) -> None:
        self.ctx = ctx
        self.cfg = ctx.settings.cascade
        self.fps = ctx.settings.perception.sample_fps
        self.fall = FallSpecialist(ctx.bundle_dir("anomaly", "fall"))
        self.hist: dict[tuple[str, int], deque] = defaultdict(lambda: deque(maxlen=int(self.fps * 6)))
        self.flagged_tracks: dict[tuple[str, int], float] = {}
        self.objects: dict[tuple[str, int], dict[str, Any]] = {}
        self.events: dict[str, Event] = {}
        self.tier2_due: list[tuple[float, str]] = []
        self.tracklet_resolver: Callable[[str, int], Optional[str]] = lambda cam, tid: None
        self.counters = {"tier1": 0, "tier2": 0, "confirmed": 0, "closed_normal": 0, "escalated": 0}
        ctx.log.append("module_loaded", "anomaly", {"fall": self.fall.name})

    # Tier 1.
    def on_frame(self, fc: FrameContext) -> list[Event]:
        out: list[Event] = []
        persons_now = {}
        for o in fc.persons:
            key = (o.camera_id, o.local_track_id)
            k = np.array(o.keypoints, np.float32) if o.keypoints is not None else None
            self.hist[key].append((fc.ts, o.bbox.as_list(), k))
            persons_now[key] = o
            ev = self._fall_check(key, fc)
            if ev:
                out.append(ev)
        for ob in fc.objects:
            ev = self._object_check(ob, fc, persons_now)
            if ev:
                out.append(ev)
        return out

    def _fall_check(self, key, fc: FrameContext) -> Optional[Event]:
        h = self.hist[key]
        if len(h) < 4 or (key in self.flagged_tracks and fc.ts - self.flagged_tracks[key] < 30):
            return None
        ts, box, k = h[-1]
        ang = torso_angle(k)
        aspect = (box[2] - box[0]) / max(1.0, box[3] - box[1])
        lying_now = (ang is not None and ang > 55) or aspect > self.cfg.fall_aspect_ratio
        was_upright = any(((torso_angle(kk) or 0) < 25 and (b[2] - b[0]) / max(1.0, b[3] - b[1]) < 0.8) for t, b, kk in list(h)[:-2] if ts - t < 4)
        if not (lying_now and was_upright):
            return None
        self.flagged_tracks[key] = fc.ts
        tracklet = self.tracklet_resolver(key[0], key[1])
        ev = Event(
            event_id=f"ev-{uuid.uuid4().hex[:10]}",
            kind="fall",
            camera_id=key[0],
            ts_start=ts,
            ts_end=ts,
            frame_idx=fc.frame_idx,
            tracklet_ids=[tracklet] if tracklet else [],
            score=round(min(1.0, 0.5 + ((ang or 0) - 55) / 70 + max(0.0, aspect - 1.0) / 2), 3),
            severity=Severity.high,
            tier=1,
            source_module="anomaly",
            payload={"local_track_id": key[1], "torso_angle_deg": None if ang is None else round(ang, 1), "aspect": round(aspect, 2), "tier1": "posture change after upright"},
        )
        self._register(ev, due=fc.ts + 2.0)
        return ev

    def _object_check(self, ob, fc: FrameContext, persons_now) -> Optional[Event]:
        key = (ob.camera_id, ob.local_track_id)
        c = np.array([(ob.bbox.x1 + ob.bbox.x2) / 2, (ob.bbox.y1 + ob.bbox.y2) / 2])
        st = self.objects.get(key)
        if st is None:
            owner, owner_h = None, None
            best = 1e9
            for pk, p in persons_now.items():
                pc = np.array([(p.bbox.x1 + p.bbox.x2) / 2, p.bbox.y2])
                d = float(np.linalg.norm(pc - c))
                if d < best:
                    best, owner, owner_h = d, pk[1], p.bbox.h
            st = {"first_ts": fc.ts, "center": c, "owner_track": owner, "owner_h": owner_h or 120.0, "flagged": False, "moved": False,
                  "owner_tracklet": self.tracklet_resolver(ob.camera_id, owner) if owner else None}
            self.objects[key] = st
            return None
        if np.linalg.norm(c - st["center"]) > 8:
            st.update(first_ts=fc.ts, center=c, moved=True)
            return None
        if st["flagged"] or fc.ts - st["first_ts"] < self.cfg.abandoned_seconds:
            return None
        radius = self.cfg.abandoned_owner_distance * st["owner_h"] * 0.5
        owner_near = False
        for pk, p in persons_now.items():
            pc = np.array([(p.bbox.x1 + p.bbox.x2) / 2, p.bbox.y2])
            if pk[1] == st["owner_track"] and np.linalg.norm(pc - c) < radius:
                owner_near = True
        if owner_near:
            return None
        st["flagged"] = True
        if st["owner_track"] is not None and not st.get("owner_tracklet"):
            st["owner_tracklet"] = self.tracklet_resolver(ob.camera_id, st["owner_track"])
        ev = Event(
            event_id=f"ev-{uuid.uuid4().hex[:10]}",
            kind="abandoned_object",
            camera_id=ob.camera_id,
            ts_start=st["first_ts"],
            ts_end=fc.ts,
            frame_idx=fc.frame_idx,
            tracklet_ids=[st["owner_tracklet"]] if st.get("owner_tracklet") else [],
            object_track_ids=[ob.local_track_id],
            score=0.6,
            severity=Severity.medium,
            tier=1,
            source_module="anomaly",
            payload={"object_label": ob.label, "still_seconds": round(fc.ts - st["first_ts"], 1), "owner_tracklet": st.get("owner_tracklet"), "bbox": ob.bbox.as_list(), "tier1": "track rule: object still, owner moved away"},
        )
        self._register(ev, due=fc.ts + 0.5)
        return ev

    def _register(self, ev: Event, due: float) -> None:
        self.events[ev.event_id] = ev
        self.tier2_due.append((due, ev.event_id))
        self.counters["tier1"] += 1

    # Tier 2.
    def due_second_looks(self, now: float) -> list[Event]:
        ready = [eid for t, eid in self.tier2_due if t <= now]
        self.tier2_due = [(t, eid) for t, eid in self.tier2_due if t > now]
        out = []
        for eid in ready:
            ev = self.events[eid]
            self.second_look(ev, now)
            out.append(ev)
        return out

    def second_look(self, ev: Event, now: float) -> Event:
        self.counters["tier2"] += 1
        ev.tier = 2
        if ev.kind == "fall":
            key = (ev.camera_id, ev.payload["local_track_id"])
            h = [x for x in self.hist[key] if x[0] >= ev.ts_start - 2.0]
            if not h:
                h = list(self.hist[key])
            p, info = self.fall.probability([x[2] for x in h], [x[1] for x in h], self.fps)
            ev.payload["tier2"] = {"specialist": self.fall.name, "p_fall": round(p, 3), **info}
            ev.score = round(p, 3)
            ev.ts_end = max(ev.ts_end, h[-1][0])
        elif ev.kind == "abandoned_object":
            owner = ev.payload.get("owner_tracklet")
            known_owner = bool(owner)
            # The owner has left; whether that is harmful depends on where they went, which is a
            # question for Module 2 and the reasoning agent, so Tier 2 stays deliberately uncertain.
            ev.score = 0.55 if known_owner else 0.6
            ev.payload["tier2"] = {"specialist": "rule:owner-departed", "owner_known": known_owner, "p_harm": ev.score}
        p = ev.score
        if ev.kind == "abandoned_object":
            ev.status = EventStatus.escalated
        elif p >= self.cfg.tier2_confident_harm:
            ev.status = EventStatus.confirmed
            ev.severity = Severity.critical if ev.kind == "fall" else Severity.high
        elif p <= self.cfg.tier2_confident_normal:
            ev.status = EventStatus.closed_normal
            ev.severity = Severity.info
        else:
            ev.status = EventStatus.escalated
        self.counters[{"confirmed": "confirmed", "closed_normal": "closed_normal"}.get(ev.status.value, "escalated")] += 1
        return ev

    # Orchestrator tools.
    def tools(self) -> list[ToolSpec]:
        return [
            ToolSpec(
                "get_event",
                "Read the stored record of an event: kind, camera, times, involved tracklets, Tier 1 and Tier 2 findings.",
                {"type": "object", "properties": {"event_id": {"type": "string"}}, "required": ["event_id"]},
                self.tool_get_event,
                "anomaly",
            ),
            ToolSpec(
                "m1_what_is_it",
                "Module 1 Level 2. Run the specialist second look on an event and return the most likely kind with a probability.",
                {"type": "object", "properties": {"event_id": {"type": "string"}}, "required": ["event_id"]},
                self.tool_what_is_it,
                "anomaly",
            ),
            ToolSpec(
                "m1_how_urgent",
                "Module 1 Level 3. Estimate urgency (info, low, medium, high, critical) from the event kind, its persistence and Tier 2 findings.",
                {"type": "object", "properties": {"event_id": {"type": "string"}}, "required": ["event_id"]},
                self.tool_how_urgent,
                "anomaly",
            ),
        ]

    def _event(self, event_id: str) -> Optional[dict[str, Any]]:
        ev = self.events.get(event_id)
        return ev.model_dump(mode="json") if ev else self.ctx.store.get("event", event_id)

    def tool_get_event(self, event_id: str) -> dict[str, Any]:
        e = self._event(event_id)
        if not e:
            return {"result": {"error": f"no event {event_id}"}, "claims": []}
        kind = e["kind"].replace("_", " ")
        article = "an" if kind[0] in "aeiou" else "a"
        text = f"Event {event_id} is {article} {kind} flag on {e['camera_id']} with Tier 2 status {e['status'].replace('_', ' ')}."
        claims = [{"text": text, "topic": f"event_flag:{event_id}={e['kind']}", "confidence": 1.0, "direct_data": True, "evidence_refs": e.get("evidence_refs", [])[:2]}]
        if e["kind"] == "abandoned_object":
            claims.append({"text": f"The object stayed still for {e['payload'].get('still_seconds')} s and the person nearest to it when it appeared ({e['payload'].get('owner_tracklet') or 'unknown'}) moved away.", "topic": f"object_left:{event_id}", "confidence": 1.0, "direct_data": True, "evidence_refs": e.get("evidence_refs", [])[:1]})
        return {"result": e, "claims": claims}

    def tool_what_is_it(self, event_id: str) -> dict[str, Any]:
        e = self._event(event_id)
        if not e:
            return {"result": {"error": f"no event {event_id}"}, "claims": []}
        t2 = e.get("payload", {}).get("tier2", {})
        if e["kind"] == "fall":
            p = t2.get("p_fall", e["score"])
            label = "fall" if p >= 0.5 else "not a fall"
            text = f"The fall specialist ({t2.get('specialist')}) gives probability {p:.2f} that this is a fall (torso angle {t2.get('torso_angle_deg')} degrees, box aspect {t2.get('aspect')})."
            return {"result": {"kind": label, "probability": p, "details": t2}, "claims": [{"text": text, "topic": f"event_kind:{event_id}={'fall' if p >= 0.5 else 'normal'}", "confidence": float(p if p >= 0.5 else 1 - p), "direct_data": False, "evidence_refs": e.get("evidence_refs", [])[:1]}]}
        text = f"Module 1 classifies this as an unattended object: still for {e['payload'].get('still_seconds')} s with its owner gone from view."
        return {"result": {"kind": "abandoned_object", "probability": e["score"], "details": t2}, "claims": [{"text": text, "topic": f"event_kind:{event_id}=abandoned_object", "confidence": float(e["score"]), "direct_data": False, "evidence_refs": e.get("evidence_refs", [])[:1]}]}

    def tool_how_urgent(self, event_id: str) -> dict[str, Any]:
        e = self._event(event_id)
        if not e:
            return {"result": {"error": f"no event {event_id}"}, "claims": []}
        if e["kind"] == "fall":
            sev = "critical" if e["score"] >= self.cfg.tier2_confident_harm else "high"
            why = "a person is on the ground and not getting up" if sev == "critical" else "a possible fall that needs a person to check"
        elif e["kind"] == "abandoned_object":
            still = float(e["payload"].get("still_seconds") or 0)
            sev = "high" if still > 60 else "medium"
            why = f"an object has been left for {still:.0f} s"
        else:
            sev, why = e.get("severity", "medium"), "default urgency for this kind"
        return {"result": {"severity": sev, "reason": why}, "claims": [{"text": f"Urgency is {sev}: {why}.", "topic": f"urgency:{event_id}={sev}", "confidence": 0.7, "direct_data": False, "evidence_refs": []}]}

    def status(self) -> dict[str, Any]:
        return {"name": self.name, "fall_specialist": self.fall.name, **self.counters}
