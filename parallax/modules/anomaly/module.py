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

Tier 1 for the classroom kinds (``parallax.modules.anomaly.classroom``):
- Crowding: more people in view than the camera's capacity, or than a multiple of its running
  median count, for a sustained time.
- Phone use: during a timetabled class, a person whose pose shows a phone held in front of them
  or at the face for most of the last few seconds.

Every kind passes through Tier 2 before it can alert. Fall: the ``anomaly/fall`` specialist.
Abandoned object: the object is checked again a few seconds later and the flag is cleared when it
has gone. Crowding: a strict recount over the window's frames. Phone use: the local vision model
on the person's crop. Confirmed classroom kinds alert at their configured severity and do not go
to the agent; uncertain ones do.

Tier 2 uses the ``anomaly/fall`` bundle when one is registered. A bundle may ship its own feature
extractor as ``features.py`` with ``extract(keypoints, boxes, fps) -> np.ndarray``, so the module
owner's feature recipe travels with the weights and nothing has to be re-implemented here. A recipe
that needs the frame height declares ``extract(keypoints, boxes, fps, frame_h=None)``. The second
look scores windows of the bundle's ``io.window_seconds`` and applies its ``persistence_windows``
rule, so the score is computed the way the bundle's threshold was chosen.
"""

from __future__ import annotations

import importlib.util
import inspect
import json
import math
from collections import defaultdict, deque
from pathlib import Path
from typing import Any, Callable, Optional

import numpy as np

from parallax.core.ids import stable_id
from parallax.core.onnx import onnx_providers
from parallax.core.schemas import Event, EventStatus, Severity
from parallax.modules.anomaly.classroom import PHONE_PROMPT, CrowdWatch, VlmCheck, crop, parse_phone, person_only, phone_box_ok, phone_pose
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


def _confident_mid(k: np.ndarray, a: int, b: int, min_conf: float) -> Optional[np.ndarray]:
    """Mean position of joints a and b that reach min_conf, or None when neither does."""
    pts = [k[j, :2] for j in (a, b) if np.isfinite(k[j, 2]) and k[j, 2] >= min_conf and np.all(np.isfinite(k[j, :2]))]
    return np.mean(pts, 0) if pts else None


def confident_torso(k: Optional[np.ndarray], min_conf: float = 0.3) -> tuple[Optional[float], Optional[float]]:
    """Torso angle from vertical in degrees and the hip height in pixels, from confident joints only.

    Uses the same rule as the pose-window-v3 recipe: a shoulder or hip midpoint is the mean of the
    joints of that pair whose confidence reaches 0.3. Either value is None when it cannot be read.
    """
    if k is None:
        return None, None
    k = np.asarray(k, np.float32)
    sh, hp = _confident_mid(k, LSH, RSH, min_conf), _confident_mid(k, LHIP, RHIP, min_conf)
    if sh is None or hp is None:
        return None, None if hp is None else float(hp[1])
    v = hp - sh
    if np.linalg.norm(v) < 1e-3:
        return None, float(hp[1])
    return float(math.degrees(math.atan2(abs(v[0]), abs(v[1]) + 1e-6))), float(hp[1])


def pose_window_v1(kps: list[Optional[np.ndarray]], boxes: list[list[float]], fps: float) -> np.ndarray:
    """Default fall feature recipe: posture and motion statistics over a short window."""
    ang = np.array([a for a in (torso_angle(k) for k in kps) if a is not None] or [0.0])
    b = np.array(boxes, np.float32)
    aspect = (b[:, 2] - b[:, 0]) / np.maximum(1.0, b[:, 3] - b[:, 1])
    cy = (b[:, 1] + b[:, 3]) / 2
    h0 = max(1.0, float(np.median(b[:, 3] - b[:, 1])))
    vy = np.diff(cy) * fps / h0 if len(cy) > 1 else np.zeros(1)
    return np.array([ang.mean(), ang.max(), ang[-1], aspect.mean(), aspect.max(), aspect[-1], vy.max(initial=0), vy.mean() if len(vy) else 0, float(len(b)) / max(1.0, fps)], np.float32)


def load_sklearn_model(path: str | Path) -> Any:
    """Load a scikit-learn pickle, tolerating one known difference between scikit-learn versions.

    Pickles written by scikit-learn 1.6 record the Cython loss module of gradient boosting as a
    top-level ``_loss`` module, which newer versions no longer provide under that name. The alias
    below maps it to ``sklearn._loss._loss``. Any other incompatibility still raises.
    """
    import sys

    import joblib

    try:
        return joblib.load(path)
    except ModuleNotFoundError as e:
        if e.name != "_loss":
            raise
        import sklearn._loss._loss as cy_loss

        sys.modules.setdefault("_loss", cy_loss)
        return joblib.load(path)


def _cell(box: list[float], size: float = 16.0) -> str:
    """The box centre on a coarse grid. With the camera and the footage time it names an event
    without the tracker's numbering, which depends on where playback started."""
    return f"{int((box[0] + box[2]) / 2 // size)}:{int((box[1] + box[3]) / 2 // size)}"


def persisted_max(p: list[float] | np.ndarray, k: int) -> float:
    """Highest score that k consecutive windows all reach: max over i of min(p[i:i+k]).

    This is the alert rule of the Module 1 notebook (``persist_score``). With fewer than k windows
    the lowest window score is used, so a short history can only lower the score.
    """
    p = np.asarray(p, np.float64)
    if p.size == 0:
        return 0.0
    k = max(1, int(k))
    if p.size < k:
        return float(p.min())
    return float(np.max(np.min(np.stack([p[j:p.size - k + 1 + j] for j in range(k)]), axis=0)))


class FallSpecialist:
    """Tier 2 fall classifier: a registered bundle, or a transparent rule when none exists."""

    def __init__(self, bundle_dir: Optional[Path]):
        self.bundle_dir = bundle_dir
        self.model = None
        self.extract: Callable = pose_window_v1
        self.threshold = 0.5
        self.window_seconds = 0.0
        self.window_stride_seconds = 0.5
        self.persistence = 1
        self.name = "rule:fall-persistence"
        if bundle_dir is None:
            return
        m = json.loads((bundle_dir / "manifest.json").read_text())
        cal_p = bundle_dir / "calibration.json"
        cal = json.loads(cal_p.read_text()) if cal_p.exists() else {}
        self.threshold = float(cal.get("threshold", 0.5))
        self.persistence = max(1, int(cal.get("persistence_windows", 1)))
        io = m.get("io") or {}
        self.window_seconds = float(io.get("window_seconds") or 0.0)
        self.window_stride_seconds = float(io.get("window_stride_seconds") or 0.5)
        feat_py = bundle_dir / "features.py"
        if feat_py.exists():
            spec = importlib.util.spec_from_file_location("bundle_features", feat_py)
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)  # type: ignore[union-attr]
            self.extract = mod.extract
        if m["framework"] == "sklearn":
            f = next(k for k in m["files"] if k.endswith((".joblib", ".pkl")))
            self.model = ("sklearn", load_sklearn_model(bundle_dir / f))
        elif m["framework"] == "onnx":
            import onnxruntime as ort

            f = next(k for k in m["files"] if k.endswith(".onnx"))
            self.model = ("onnx", ort.InferenceSession(str(bundle_dir / f), providers=onnx_providers()))
        self.name = f"bundle:{m['name']}@{m['version']}"

    def probability(self, kps: list[Optional[np.ndarray]], boxes: list[list[float]], fps: float, frame_h: Optional[int] = None) -> tuple[float, dict[str, Any]]:
        # A recipe that normalises by frame height declares a frame_h parameter and receives it.
        if "frame_h" in inspect.signature(self.extract).parameters:
            feats = self.extract(kps, boxes, fps, frame_h=frame_h)
        else:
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

    def score_track(self, kps: list[Optional[np.ndarray]], boxes: list[list[float]], fps: float, frame_h: Optional[int] = None) -> tuple[float, dict[str, Any]]:
        """Score a stretch of one person's history the way the bundle was trained and calibrated.

        When the bundle declares ``io.window_seconds``, the history is cut into windows of that
        length every ``io.window_stride_seconds`` (0.5 s by default), each window is scored, and
        the result is the highest score that ``persistence_windows`` consecutive windows all reach,
        as in the notebook that chose the threshold. Windows with fewer than three samples are
        skipped, as in training. Without a window length (the rule, or an older bundle) the whole
        stretch is scored as one window.
        """
        n = len(boxes)
        span = int(round(self.window_seconds * fps)) if self.window_seconds > 0 else 0
        if span <= 0 or n < 3:
            p, info = self.probability(kps, boxes, fps, frame_h)
            return p, {**info, "windows": 1, "threshold": self.threshold, "persistence_windows": 1}
        step = max(1, int(round(self.window_stride_seconds * fps)))
        scores: list[float] = []
        s = 0
        while s < n:
            e = min(s + span, n)
            if e - s >= 3:
                scores.append(self.probability(kps[s:e], boxes[s:e], fps, frame_h)[0])
            if e >= n:
                break
            s += step
        p = persisted_max(scores, self.persistence)
        last_k = next((k for k in reversed(kps) if k is not None), None)
        ang = torso_angle(np.asarray(last_k, np.float32)) if last_k is not None else None
        b = boxes[-1]
        return p, {
            "torso_angle_deg": None if ang is None else round(ang, 1),
            "aspect": round(float((b[2] - b[0]) / max(1.0, b[3] - b[1])), 2),
            "windows": len(scores),
            "window_scores": [round(v, 3) for v in scores],
            "window_seconds": self.window_seconds,
            "threshold": self.threshold,
            "persistence_windows": self.persistence,
        }


class AnomalyModule(Module):
    name = "anomaly"

    def load(self, ctx) -> None:
        self.ctx = ctx
        self.cfg = ctx.settings.cascade
        self.fps = ctx.settings.perception.sample_fps
        self.fall = FallSpecialist(ctx.bundle_dir("anomaly", "fall"))
        self.hist: dict[tuple[str, int], deque] = defaultdict(lambda: deque(maxlen=int(self.fps * 6)))
        self.frame_h: dict[str, int] = {}
        self.flagged_tracks: dict[tuple[str, int], float] = {}
        self.objects: dict[tuple[str, int], dict[str, Any]] = {}
        self.events: dict[str, Event] = {}
        self.tier2_due: list[tuple[float, str]] = []
        self.tracklet_resolver: Callable[[str, int], Optional[str]] = lambda cam, tid: None
        self.counters = {"tier1": 0, "tier2": 0, "confirmed": 0, "closed_normal": 0, "escalated": 0, "phone_scans": 0}
        self.crowd = CrowdWatch(self.cfg, self.fps)
        self.phone_flagged: dict[tuple[str, int], float] = {}
        # Where on each camera a phone was last flagged (box centre and width) and when. The tracker
        # cuts a seated student into a new track every time they are hidden for a moment, so a
        # cooldown per track alone flags the same student at the same desk again and again.
        self.phone_places: dict[str, list[tuple[float, float, float, float]]] = defaultdict(list)
        # The vision model's Tier 1 looks: the look in flight per track, when each track is next
        # looked at, and the later frame each raised event waits for its second look.
        self.phone_scans: dict[tuple[str, int], tuple[Any, float]] = {}
        self.phone_next: dict[tuple[str, int], float] = {}
        self.phone_recheck: dict[tuple[str, int], tuple[str, float]] = {}
        # Tier 2 inputs kept from the Tier 1 moment: the person's crop and the vision model's pending answer.
        self.crops: dict[str, np.ndarray] = {}
        self.pending: dict[str, Any] = {}
        self.timetable = None
        tt_cfg = getattr(ctx.settings, "timetable", None)
        if self.cfg.phone_use and self.cfg.phone_class_only and tt_cfg is not None and tt_cfg.configured:
            from parallax.core.timetable import load_site_timetable

            try:
                self.timetable = load_site_timetable(tt_cfg)
            except Exception as e:  # a broken timetable must not stop the module; phone use then stays off
                ctx.log.append("anomaly_timetable_unreadable", "anomaly", {"error": f"{type(e).__name__}: {e}"})
        self.vlm: Optional[VlmCheck] = None
        ag = ctx.settings.agent
        if self.cfg.tier2_vlm and ag.vlm_base_url:
            try:
                self.vlm = VlmCheck(ag.vlm_base_url, ag.vlm_model, ctx.settings.data_class, tuple(ag.lab_hosts))
            except Exception as e:  # refused by the egress check or misconfigured: Tier 2 decides without it
                ctx.log.append("anomaly_vlm_refused", "anomaly", {"error": f"{type(e).__name__}: {e}"})
        ctx.log.append("module_loaded", "anomaly", {"fall": self.fall.name, "crowding": self.cfg.crowding, "phone_use": self.cfg.phone_use,
                                                    "phone_needs_class": self.cfg.phone_class_only, "timetable": self.timetable is not None,
                                                    "tier2_vlm": self.vlm.name if self.vlm else None})

    # Tier 1.
    def on_frame(self, fc: FrameContext) -> list[Event]:
        out: list[Event] = []
        persons_now = {}
        if fc.image is not None:
            self.frame_h[fc.camera_id] = int(fc.image.shape[0])
        for o in fc.persons:
            key = (o.camera_id, o.local_track_id)
            k = np.array(o.keypoints, np.float32) if o.keypoints is not None else None
            self.hist[key].append((fc.ts, o.bbox.as_list(), k))
            persons_now[key] = o
            ev = self._fall_check(key, fc)
            if ev:
                out.append(ev)
            ev = self._phone_check(key, fc, o)
            if ev:
                out.append(ev)
        for ob in fc.objects:
            ev = self._object_check(ob, fc, persons_now)
            if ev:
                out.append(ev)
        if self.cfg.crowding:
            ev = self._crowd_check(fc)
            if ev:
                out.append(ev)
        return out

    def _in_class(self, camera_id: str, ts: float):
        """The timetabled class in the camera's room at this moment, None outside a class. With the
        class requirement off, any moment counts (the slot is then the string \"any\")."""
        if not self.cfg.phone_class_only:
            return "any"
        if self.timetable is None:
            return None
        return self.timetable.session_for_camera(camera_id, ts)

    def _phone_check(self, key, fc: FrameContext, o) -> Optional[Event]:
        if not self.cfg.phone_use:
            return None
        # The second look of a raised event is taken on a later frame of the same person, during the
        # cooldown that keeps them from being raised again.
        recheck = self.phone_recheck.get(key)
        if recheck is not None and fc.ts >= recheck[1] and fc.image is not None and self.vlm is not None:
            c = person_only(fc.image, o.bbox.as_list())
            if c is not None and recheck[0] not in self.pending:
                self.pending[recheck[0]] = self.vlm.submit(c, PHONE_PROMPT)
            self.phone_recheck.pop(key, None)
        last = self.phone_flagged.get(key)
        if last is not None and fc.ts - last < self.cfg.phone_cooldown_seconds:
            return None
        if self.cfg.phone_tier1 == "vlm" and self.vlm is not None and fc.image is not None:
            return self._phone_scan(key, fc, o)
        # The pose rule: kept as an option for a site without the vision model. On campus footage
        # it mistook writing and a chin resting on a hand for a phone and missed students holding
        # one, so it is not the default.
        h = [x for x in self.hist[key] if fc.ts - x[0] <= self.cfg.phone_sustain_seconds]
        if not h or fc.ts - h[0][0] < 0.8 * self.cfg.phone_sustain_seconds or len(h) < 3:
            return None
        cues = [phone_pose(k, b, self.cfg.phone_hand_at_face) for _, b, k in h]
        share = sum(c is not None for c in cues) / len(cues)
        if share < self.cfg.phone_min_share or cues[-1] is None:
            return None
        cue = max(set(c for c in cues if c), key=lambda c: cues.count(c))
        return self._phone_event(key, fc, o, h[0][0], round(share, 3),
                                 {"pose_cue": cue, "pose_share": round(share, 2), "tier1": "phone pose held during a class"}, later_look=False)

    def _phone_scan(self, key, fc: FrameContext, o) -> Optional[Event]:
        """Tier 1 by the vision model: every ``phone_scan_seconds`` each person in a class is shown to
        Qwen3-VL on a crop of that person alone, with everything around them greyed out so a
        neighbour's phone cannot be read as theirs. A yes raises the event; Tier 2 asks again on a
        later frame of the same person."""
        scan = self.phone_scans.get(key)
        if scan is not None:
            fut, t_scan = scan
            if not fut.done():
                if fc.ts - t_scan > self.cfg.tier2_vlm_wait_seconds:
                    fut.cancel()
                    self.phone_scans.pop(key, None)
                return None
            self.phone_scans.pop(key, None)
            try:
                answer = parse_phone(fut.result())
            except Exception:  # the model failed on this look; the next scan tries again
                answer = "unsure"
            self.counters["phone_scans"] += 1
            if answer != "yes":
                return None
            return self._phone_event(key, fc, o, t_scan, 0.7, {"tier1": "the vision model saw a phone in use", "tier1_look_ts": t_scan},
                                     later_look=True)
        if key not in self.phone_next:
            # The first look at each person is spread over the scan interval, so a room full of
            # newly seen students does not reach the model all at once.
            self.phone_next[key] = fc.ts + (hash(key) % max(1, int(self.cfg.phone_scan_seconds)))
            return None
        if fc.ts < self.phone_next[key] or self._phone_inflight(fc.ts) >= self.cfg.phone_max_inflight:
            return None
        if self._in_class(fc.camera_id, fc.ts) is None:
            self.phone_next[key] = fc.ts + self.cfg.phone_scan_seconds
            return None
        self.phone_next[key] = fc.ts + self.cfg.phone_scan_seconds
        if not phone_box_ok(o.bbox.as_list(), fc.image.shape):
            return None
        c = person_only(fc.image, o.bbox.as_list())
        if c is not None:
            self.phone_scans[key] = (self.vlm.submit(c, PHONE_PROMPT), fc.ts)
        return None

    def _phone_inflight(self, ts: float) -> int:
        """Looks still waiting for the model. A look is collected only when its track is seen again,
        so the look of a person who left would otherwise count forever and, once six had piled up,
        stop all scanning; finished or expired looks of tracks no longer in view are dropped here."""
        wait = self.cfg.tier2_vlm_wait_seconds
        for k, (fut, t_scan) in list(self.phone_scans.items()):
            if ts - t_scan > 2 * wait or (fut.done() and ts - t_scan > wait):
                if not fut.done():
                    fut.cancel()
                self.phone_scans.pop(k, None)
        return sum(1 for fut, _t in self.phone_scans.values() if not fut.done())

    def _phone_event(self, key, fc: FrameContext, o, ts_start: float, score: float, found: dict, later_look: bool) -> Optional[Event]:
        slot = self._in_class(fc.camera_id, fc.ts)
        if slot is None:
            return None
        self.phone_flagged[key] = fc.ts
        b = o.bbox.as_list()
        cx, cy, w = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2, max(1.0, b[2] - b[0])
        places = [p for p in self.phone_places[fc.camera_id] if fc.ts - p[0] < self.cfg.phone_cooldown_seconds]
        self.phone_places[fc.camera_id] = places
        if any(abs(cx - px) < 0.6 * max(w, pw) and abs(cy - py) < 0.6 * max(w, pw) for _, px, py, pw in places):
            return None
        places.append((fc.ts, cx, cy, w))
        # How serious a phone is depends on what the class is doing, which a teacher or operator
        # sets on the class page (parallax.analytics.class_mode): a quiet note in a lecture, a high
        # alert in a closed-book quiz or exam, and nothing at all in an open-book activity.
        severity, mode = self.cfg.phone_severity, None
        if slot != "any" and getattr(self.ctx, "store", None) is not None:
            from parallax.analytics import class_mode

            m = class_mode.mode_for_slot(self.ctx, slot, fc.ts)
            mode = {"mode": m["mode"], "set_by": m.get("set_by")}
            if m.get("set_by"):
                severity = class_mode.phone_severity(m["mode"])
                if severity is None:
                    return None
        tracklet = self.tracklet_resolver(key[0], key[1])
        ev = Event(
            event_id=stable_id("ev", key[0], "phone_use", float(fc.ts), _cell(b)),
            kind="phone_use",
            camera_id=key[0],
            ts_start=ts_start,
            ts_end=fc.ts,
            frame_idx=fc.frame_idx,
            tracklet_ids=[tracklet] if tracklet else [],
            score=score,
            severity=severity,
            tier=1,
            source_module="anomaly",
            payload={"local_track_id": key[1], "bbox": b, **found, "class": None if slot == "any" else slot.label, "class_mode": mode},
        )
        due = fc.ts + (self.cfg.phone_recheck_seconds + 1.0 if later_look else 2.0)
        if not self._register(ev, due=due):
            return None
        if fc.image is not None:
            c = person_only(fc.image, b) if later_look else crop(fc.image, b)
            if c is not None:
                self.crops[ev.event_id] = c
                if self.vlm is not None and not later_look:
                    self.pending[ev.event_id] = self.vlm.submit(c, PHONE_PROMPT)
        if later_look:
            self.phone_recheck[key] = (ev.event_id, fc.ts + self.cfg.phone_recheck_seconds)
        return ev

    def _crowd_check(self, fc: FrameContext) -> Optional[Event]:
        boxes = [o.bbox.as_list() for o in fc.persons]
        scores = [float(getattr(o, "score", 1.0) or 0.0) for o in fc.persons]
        spell = self.crowd.update(fc.camera_id, fc.ts, boxes, scores)
        if spell is None:
            return None
        ev = Event(
            event_id=stable_id("ev", fc.camera_id, "crowding", float(spell["start"])),
            kind="crowding",
            camera_id=fc.camera_id,
            ts_start=spell["start"],
            ts_end=fc.ts,
            frame_idx=fc.frame_idx,
            tracklet_ids=[],
            score=round(min(1.0, spell["count_median"] / max(1.0, spell["limit"]) * 0.8), 3),
            severity=self.cfg.crowding_severity,
            tier=1,
            source_module="anomaly",
            payload={**spell, "tier1": f"{spell['count_now']} people in view, limit {spell['limit']} ({spell['basis']}), for {spell['sustained_seconds']} s"},
        )
        return ev if self._register(ev, due=fc.ts + 5.0) else None

    def _fall_check(self, key, fc: FrameContext) -> Optional[Event]:
        h = self.hist[key]
        if len(h) < 4 or (key in self.flagged_tracks and fc.ts - self.flagged_tracks[key] < 30):
            return None
        ts, box, k = h[-1]
        ang, hip = confident_torso(k)
        bh = max(1.0, box[3] - box[1])
        aspect = (box[2] - box[0]) / bh
        # Lying now: a confidently read torso close to horizontal, in a box that is not tall and
        # narrow (a horizontal torso in a standing-shaped box is a pose error). A box wider than tall
        # counts on its own only when the pose source gives no keypoints at all: people seated at
        # desks have wide boxes with upright torsos, and when keypoints exist but the hips cannot
        # be read, the usual cause is a desk hiding them, not a fall.
        if ang is not None:
            lying_now = ang > 55 and aspect >= 0.7
        else:
            lying_now = k is None and aspect > self.cfg.fall_aspect_ratio
        if not lying_now:
            return None
        # A fall is a fast change: the person stood upright moments ago (the most recent upright
        # sample, at most 2.5 s back) and the hip has dropped since by at least fall_drop_fraction
        # of the standing body height. Sitting down keeps the torso upright, and a seated person
        # never passes the upright test, so neither is flagged.
        up = None
        for t, b, kk in reversed(list(h)[:-1]):
            if ts - t > 2.5:
                break
            a, hy = confident_torso(kk)
            b_h = max(1.0, b[3] - b[1])
            if a is not None and a < 25 and (b[2] - b[0]) / b_h < 0.8:
                up = (t, hy, b, b_h)
                break
            if a is None and kk is None and ang is None and (b[2] - b[0]) / b_h < 0.6:
                up = (t, None, b, b_h)
                break
        if up is None:
            return None
        t_up, hip_up, b_up, h_up = up
        if hip is not None and hip_up is not None:
            drop = (hip - hip_up) / h_up
        else:
            # Without readable hips, the box centre stands in for the hip and the box must also
            # have collapsed in height, as it does when a standing person ends up on the floor.
            drop = ((box[1] + box[3]) / 2 - (b_up[1] + b_up[3]) / 2) / h_up
            if bh > 0.7 * h_up:
                return None
        if drop < self.cfg.fall_drop_fraction:
            return None
        self.flagged_tracks[key] = fc.ts
        tracklet = self.tracklet_resolver(key[0], key[1])
        ev = Event(
            event_id=stable_id("ev", key[0], "fall", float(ts), _cell(box)),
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
            payload={"local_track_id": key[1], "torso_angle_deg": None if ang is None else round(ang, 1), "aspect": round(aspect, 2), "hip_drop": round(float(drop), 2), "seconds_since_upright": round(ts - t_up, 1), "tier1": "fast drop from upright to lying"},
        )
        return ev if self._register(ev, due=fc.ts + 2.0) else None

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
            st.update(first_ts=fc.ts, center=c, moved=True, last_ts=fc.ts)
            return None
        st["last_ts"] = fc.ts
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
            event_id=stable_id("ev", ob.camera_id, "abandoned_object", float(st["first_ts"]), _cell(ob.bbox.as_list())),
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
            payload={"object_label": ob.label, "still_seconds": round(fc.ts - st["first_ts"], 1), "owner_tracklet": st.get("owner_tracklet"), "bbox": ob.bbox.as_list(),
                     "object_key": [ob.camera_id, ob.local_track_id], "tier1": "track rule: object still, owner moved away"},
        )
        return ev if self._register(ev, due=fc.ts + self.cfg.abandoned_recheck_seconds) else None

    def _register(self, ev: Event, due: float) -> bool:
        """Keep a new Tier 1 flag and schedule its second look. Returns False when the same event
        is already stored: the footage is being played again, so it is not flagged, looked at,
        alerted or investigated a second time."""
        store = getattr(self.ctx, "store", None)  # None when Tier 1 runs on its own, as in unit tests
        if store is not None and store.get("event", ev.event_id) is not None:
            self.counters["replayed"] = self.counters.get("replayed", 0) + 1
            self.ctx.log.append("event_replay_recognised", "anomaly", {"event_id": ev.event_id, "kind": ev.kind, "camera_id": ev.camera_id})
            return False
        self.events[ev.event_id] = ev
        self.tier2_due.append((due, ev.event_id))
        self.counters["tier1"] += 1
        return True

    # Tier 2.
    def due_second_looks(self, now: float) -> list[Event]:
        ready = [(t, eid) for t, eid in self.tier2_due if t <= now]
        self.tier2_due = [(t, eid) for t, eid in self.tier2_due if t > now]
        out = []
        for due, eid in ready:
            fut = self.pending.get(eid)
            # A second look that needs the vision model waits for its answer, for at most
            # tier2_vlm_wait_seconds of footage, and is then decided without it.
            if fut is not None and not fut.done() and now - due < self.cfg.tier2_vlm_wait_seconds:
                self.tier2_due.append((now + 1.0, eid))
                continue
            ev = self.events[eid]
            self.second_look(ev, now)
            out.append(ev)
        return out

    def second_look(self, ev: Event, now: float) -> Event:
        self.counters["tier2"] += 1
        ev.tier = 2
        if ev.kind == "fall":
            key = (ev.camera_id, ev.payload["local_track_id"])
            # The stretch starts one window before the Tier 1 flag, so the windows that cover the
            # fall itself are scored as well as the ones after it.
            h = [x for x in self.hist[key] if x[0] >= ev.ts_start - max(2.0, self.fall.window_seconds)]
            if not h:
                h = list(self.hist[key])
            p, info = self.fall.score_track([x[2] for x in h], [x[1] for x in h], self.fps, self.frame_h.get(ev.camera_id))
            ev.payload["tier2"] = {"specialist": self.fall.name, "p_fall": round(p, 3), "above_threshold": bool(p >= self.fall.threshold), **info}
            ev.score = round(p, 3)
            ev.ts_end = max(ev.ts_end, h[-1][0])
        elif ev.kind == "abandoned_object":
            owner = ev.payload.get("owner_tracklet")
            known_owner = bool(owner)
            key = tuple(ev.payload.get("object_key") or ())
            st = self.objects.get(key) if key else None
            last = st.get("last_ts") if st else None
            # The object is looked at again: if the tracker has not seen it still in place for the
            # last few seconds, it was picked up or was never there, and the flag is cleared.
            still_there = last is not None and now - last <= max(3.0, self.cfg.abandoned_recheck_seconds) and not (st or {}).get("moved_since_flag")
            if not still_there:
                ev.score = 0.1
                ev.payload["tier2"] = {"specialist": "rule:object-recheck", "still_there": False, "last_seen_ts": last, "p_harm": ev.score}
                return self._decide(ev, closed=True)
            # The owner has left; whether that is harmful depends on where they went, which is a
            # question for Module 2 and the reasoning agent, so Tier 2 stays deliberately uncertain.
            ev.score = 0.55 if known_owner else 0.6
            ev.payload["tier2"] = {"specialist": "rule:owner-departed", "still_there": True, "owner_known": known_owner, "p_harm": ev.score}
        elif ev.kind == "crowding":
            p = ev.payload
            rc, nf = self.crowd.recount(ev.camera_id, ev.ts_start, now)
            lim = float(p.get("limit") or 1.0)
            ev.payload["tier2"] = {"specialist": f"rule:strict-recount (score >= {self.cfg.crowding_min_score})", "recount_median": rc, "frames": nf, "limit": lim}
            if rc is None:
                return self._decide(ev, escalate=True)
            ev.score = round(min(1.0, rc / max(1.0, lim) * 0.8), 3)
            if rc >= lim:
                return self._decide(ev, confirmed=True)
            return self._decide(ev, closed=rc < 0.8 * lim, escalate=rc >= 0.8 * lim)
        elif ev.kind == "phone_use":
            return self._phone_second_look(ev)
        p = ev.score
        # A fall bundle's calibrated threshold can only make the cascade more careful: a fall is
        # confirmed only at or above both the cascade's confident-harm level and the threshold,
        # and closed only below both the confident-normal level and the threshold.
        thr = self.fall.threshold if ev.kind == "fall" else None
        if ev.kind == "abandoned_object":
            ev.status = EventStatus.escalated
        elif p >= self.cfg.tier2_confident_harm and (thr is None or p >= thr):
            ev.status = EventStatus.confirmed
            ev.severity = Severity.critical if ev.kind == "fall" else Severity.high
        elif p <= self.cfg.tier2_confident_normal and (thr is None or p < thr):
            ev.status = EventStatus.closed_normal
            ev.severity = Severity.info
        else:
            ev.status = EventStatus.escalated
        self.counters[{"confirmed": "confirmed", "closed_normal": "closed_normal"}.get(ev.status.value, "escalated")] += 1
        return ev

    def _decide(self, ev: Event, confirmed: bool = False, closed: bool = False, escalate: bool = False) -> Event:
        """Set a Tier 2 outcome for a kind with its own decision rule. A confirmed classroom kind keeps
        its configured severity; a cleared one drops to info."""
        if confirmed:
            ev.status = EventStatus.confirmed
        elif closed:
            ev.status = EventStatus.closed_normal
            ev.severity = Severity.info
        else:
            ev.status = EventStatus.escalated
        self.counters[{"confirmed": "confirmed", "closed_normal": "closed_normal"}.get(ev.status.value, "escalated")] += 1
        self.crops.pop(ev.event_id, None)
        self.ctx.log.append("tier2_decided", "anomaly", {"event_id": ev.event_id, "kind": ev.kind, "status": ev.status.value,
                                                         "score": ev.score, "tier2": ev.payload.get("tier2")})
        return ev

    def _phone_second_look(self, ev: Event) -> Event:
        fut = self.pending.pop(ev.event_id, None)
        answer, error = None, None
        if fut is not None and fut.done():
            try:
                answer = parse_phone(fut.result())
            except Exception as e:  # the model failed; the pose decides below
                error = f"{type(e).__name__}: {e}"
        elif fut is not None:
            fut.cancel()
            error = "the vision model did not answer in time"
        if answer is not None:
            ev.payload["tier2"] = {"specialist": self.vlm.name if self.vlm else "vlm", "answer": answer}
            ev.score = {"yes": 0.9, "no": 0.1}.get(answer, 0.5)
            return self._decide(ev, confirmed=answer == "yes", closed=answer == "no", escalate=answer == "unsure")
        if "pose_share" not in ev.payload:
            # Raised by the vision model but its second look never came (the person left the view
            # or the model was busy): neither confirmed nor cleared, so an operator decides.
            ev.payload["tier2"] = {"specialist": self.vlm.name if self.vlm else "vlm", "error": error or "no second look was taken"}
            return self._decide(ev, confirmed=False, closed=False, escalate=True)
        # Without the model, only a pose held for almost the whole window confirms; a weak share clears.
        share = float(ev.payload.get("pose_share") or 0.0)
        ev.payload["tier2"] = {"specialist": "rule:pose-share (no vision model)", "pose_share": share, "error": error or "no vision model configured"}
        ev.score = round(share, 3)
        return self._decide(ev, confirmed=share >= 0.95, closed=share < 0.8, escalate=0.8 <= share < 0.95)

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
        if e["kind"] == "crowding":
            pl = e.get("payload", {})
            text = (f"Tier 1 counted {pl.get('count_now')} people in view against a limit of {pl.get('limit')} ({pl.get('basis')}); "
                    f"the strict recount gives a median of {t2.get('recount_median')} over {t2.get('frames')} frames.")
            return {"result": {"kind": "crowding", "probability": e["score"], "details": t2}, "claims": [{"text": text, "topic": f"event_kind:{event_id}=crowding", "confidence": float(e["score"]), "direct_data": True, "evidence_refs": e.get("evidence_refs", [])[:1]}]}
        if e["kind"] == "phone_use":
            pl = e.get("payload", {})
            text = (f"The pose showed a phone cue ({pl.get('pose_cue')}) in {pl.get('pose_share')} of the samples during {pl.get('class') or 'a class'}; "
                    f"the second look ({t2.get('specialist')}) answered {t2.get('answer', 'nothing')}.")
            return {"result": {"kind": "phone_use", "probability": e["score"], "details": t2}, "claims": [{"text": text, "topic": f"event_kind:{event_id}=phone_use", "confidence": float(e["score"]), "direct_data": False, "evidence_refs": e.get("evidence_refs", [])[:1]}]}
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
        elif e["kind"] == "crowding":
            sev, why = self.cfg.crowding_severity.value, f"{e['payload'].get('count_now')} people in view against a limit of {e['payload'].get('limit')}"
        elif e["kind"] == "phone_use":
            sev, why = self.cfg.phone_severity.value, "a phone in use during a class"
        else:
            sev, why = e.get("severity", "medium"), "default urgency for this kind"
        return {"result": {"severity": sev, "reason": why}, "claims": [{"text": f"Urgency is {sev}: {why}.", "topic": f"urgency:{event_id}={sev}", "confidence": 0.7, "direct_data": False, "evidence_refs": []}]}

    def status(self) -> dict[str, Any]:
        return {"name": self.name, "fall_specialist": self.fall.name, **self.counters}
