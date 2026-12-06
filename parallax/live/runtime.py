"""The live pipeline.

Ingestion -> shared perception (once per frame) -> Tier 1 always-on checks -> Tier 2 second look
on flagged moments -> Tier 3 reasoning agent for uncertain cases and operator questions ->
verdicts, alerts and the activity log. Recorded files from several days replay on one clock:
within a recording session cameras are synchronised (optionally in real time for a demo), and
the clock jumps across the gap between sessions.
"""

from __future__ import annotations

import datetime as _dt
import hashlib
import queue
import random
import threading
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Optional

import cv2
import numpy as np

from parallax.core.context import Context
from parallax.core.ids import stable_id
from parallax.core.schemas import Camera, Event, EventStatus, Verdict
from parallax.live.activity import ActivityLog
from parallax.modules.anomaly.module import AnomalyModule
from parallax.modules.base import FrameContext, ToolSpec
from parallax.modules.reid.module import ReIDModule
from parallax.modules.search.module import SearchModule
from parallax.orchestrator.agent import Orchestrator
from parallax.perception.pipeline import Perception
from parallax.perception.video import Feed, merged_feeds
from parallax.pipelines.evaluation.attire import AttireAnalysis

# Realtime mode skips frames once processing is this many wall seconds behind the footage clock.
REALTIME_LAG_S = 0.5
# A case waits at most this many seconds of footage for the people involved to be identified.
CASE_WAIT_FOOTAGE_S = 25.0

SEVERITY_BGR = {"critical": (40, 40, 230), "high": (40, 60, 230), "medium": (30, 160, 240), "low": (160, 160, 160), "info": (160, 160, 160)}


def id_colour(gid: Optional[str]) -> tuple[int, int, int]:
    if not gid:
        return (200, 200, 200)
    h = int(hashlib.md5(gid.encode()).hexdigest()[:6], 16)
    hue = h % 180
    c = cv2.cvtColor(np.uint8([[[hue, 200, 255]]]), cv2.COLOR_HSV2BGR)[0, 0]
    return int(c[0]), int(c[1]), int(c[2])


class Runtime:
    def __init__(self, ctx: Context):
        self.ctx = ctx
        # Every random number generator starts from the run's seed, so a replay is repeatable.
        self.seed = int(ctx.settings.live.seed)
        random.seed(self.seed)
        np.random.seed(self.seed)
        self.mode = ctx.settings.live.mode
        from parallax.core.strict import check_models

        # Stops here when a stand-in would run without being allowed; the allowed ones are logged and reported.
        self.standins = check_models(ctx.settings, ctx)
        for s in self.standins:
            ctx.log.append("standin_in_use", "live", s.to_dict())
        s = ctx.settings
        if s.perception.cache:
            from parallax.perception.cache import CachedPerception, load_cache

            self.perception = CachedPerception(load_cache(s.perception.cache))
        else:
            self.perception = Perception(s.perception)
        self.reid = ReIDModule()
        self.anomaly = AnomalyModule()
        self.search = SearchModule()
        for m in (self.reid, self.anomaly, self.search):
            m.load(ctx)
        self.activity = ActivityLog(ctx, s.activity.window_seconds)
        self.search.bind_appearance(self.reid)
        self.analysis = AttireAnalysis(ctx)
        self.descriptions: dict[str, str] = {}
        if s.live.descriptions_file and Path(s.live.descriptions_file).exists():
            import json as _json

            for line in Path(s.live.descriptions_file).read_text(encoding="utf-8").splitlines():
                row = _json.loads(line)
                tid = (row.get("source") or {}).get("tracklet_id")
                if tid and row.get("text"):
                    self.descriptions[tid] = str(row["text"])
        self.reid.listeners += [self.search.on_tracklet_closed, self.activity.on_tracklet]
        self.anomaly.tracklet_resolver = self.reid.tracklet_for
        tools: list[ToolSpec] = self.reid.tools() + self.anomaly.tools() + self.search.tools()
        tools.append(
            ToolSpec(
                "activity_who_passed",
                "Activity log. List who passed a camera in a time range (unix seconds), from the per-person entries.",
                {"type": "object", "properties": {"camera_id": {"type": "string"}, "ts_from": {"type": "number"}, "ts_to": {"type": "number"}}, "required": ["camera_id", "ts_from", "ts_to"]},
                self.activity.tool_who_passed,
                "activity",
            )
        )
        self.orchestrator = Orchestrator(ctx, tools, self.frame_for)
        self.cameras: dict[str, Camera] = {}
        for c in s.cameras:
            self.cameras.setdefault(c.camera_id, c)
        self.latest_jpeg: dict[str, bytes] = {}
        # Footage time and frame number of the newest processed frame per camera: the web app shows
        # these, so the operator always sees the server's own clock.
        self.latest_ts: dict[str, float] = {}
        self.latest_frame_idx: dict[str, int] = {}
        self.latest_frame: dict[str, np.ndarray] = {}
        self.frame_cond = threading.Condition()
        self.cases: "queue.Queue[tuple[str, Optional[str]]]" = queue.Queue()
        self.metrics: dict[str, Any] = {"fps": {}, "frames": defaultdict(int), "latency_ms": {}, "tier_counts": {}, "api_cost_usd": 0.0, "queue": 0, "sim_time": None, "cases": 0, "alerts": 0, "dropped": 0, "mode": self.mode}
        self._fps_t: dict[str, float] = {}
        self.running = False
        self.finished = False
        self.stop_flag = threading.Event()
        self.started_at = time.time()
        self.sim_time: Optional[float] = None
        self.banner: dict[str, tuple[float, str, str]] = {}
        # In replay mode cases wait here and run on the playback loop, in footage order, once the
        # people involved have been identified. In realtime mode a worker thread takes them.
        self._pending_cases: list[str] = []
        if self.mode == "realtime":
            self._worker = threading.Thread(target=self._case_worker, daemon=True, name="case-worker")
            self._worker.start()

    # Playback.
    def sessions(self) -> list[list[Camera]]:
        groups: dict[str, list[Camera]] = defaultdict(list)
        for c in self.ctx.settings.cameras:
            f = Feed(c, self.ctx.settings.perception.sample_fps)
            day = _dt.datetime.fromtimestamp(f.start_ts).strftime("%Y-%m-%d") if not f.is_stream else "live"
            f.close()
            groups[day].append(c)
        return [groups[k] for k in sorted(groups)]

    def run(self) -> None:
        self.running = True
        self.ctx.log.append("live_start", "live", {"cameras": sorted(self.cameras), "recordings": len(self.ctx.settings.cameras), "mode": self.mode, "seed": self.seed})
        live_cfg = self.ctx.settings.live
        passes = 0
        try:
            while True:
                self._play_once(live_cfg, passes)
                passes += 1
                if not live_cfg.loop or self.stop_flag.is_set():
                    break
        finally:
            self.running = False
            self.finished = True
            self.ctx.log.append("live_stop", "live", {"frames": dict(self.metrics["frames"]), "passes": passes})

    def _play_once(self, live_cfg, passes: int) -> None:
        """One pass over the footage. On a looped replay each later pass is shifted in time, so the modules
        see a recording that carries on instead of the same minutes arriving twice."""
        shift = 0.0
        if passes and live_cfg.window_s and len(live_cfg.window_s) == 2:
            shift = passes * (float(live_cfg.window_s[1]) - float(live_cfg.window_s[0]) + 600.0)
        if True:
            for cams in self.sessions():
                if self.stop_flag.is_set():
                    break
                feeds = []
                for c in cams:
                    try:
                        if live_cfg.window_s and len(live_cfg.window_s) == 2:
                            from parallax.pipelines.annotation.auto import _make_feed

                            feeds.append(_make_feed(c, self.ctx.settings.perception.sample_fps, (live_cfg.window_s[0], live_cfg.window_s[1])))
                        else:
                            feeds.append(Feed(c, self.ctx.settings.perception.sample_fps))
                    except RuntimeError as e:
                        self.ctx.log.append("feed_dropped", "live", {"camera_id": c.camera_id, "reason": str(e)})
                wall0, sim0 = time.time(), None
                last_ts = 0.0
                for fr in merged_feeds(feeds):
                    if self.stop_flag.is_set():
                        break
                    if shift:
                        # The recorder time stays the same, so the perception cache still finds the frame.
                        fr.ts += shift
                        fr.clock_offset_s += shift
                    if sim0 is None:
                        sim0 = fr.ts
                    if live_cfg.realtime:
                        delay = (fr.ts - sim0) / max(0.05, live_cfg.speed) - (time.time() - wall0)
                        if delay > 0:
                            time.sleep(min(delay, 1.0))
                        elif self.mode == "realtime" and delay < -REALTIME_LAG_S:
                            # Behind the clock on a live feed: skip to stay current. Replay mode never does this.
                            self.metrics["dropped"] += 1
                            continue
                    self.process(fr)
                    self._run_ready_cases(fr.ts)
                    last_ts = fr.ts
                for f in feeds:
                    f.close()
                self.reid.flush(last_ts + 1)
                for ev in self.anomaly.due_second_looks(last_ts + 60):
                    self._after_tier2(ev)
                self._run_ready_cases(last_ts, force=True)
                for s in self.activity.tick(last_ts, force=True):
                    pass
                self.analysis.tick(last_ts, force=True)
                self.ctx.log.append("session_end", "live", {"cameras": [c.camera_id for c in cams], "sim_time": last_ts})

    def stop(self) -> None:
        self.stop_flag.set()

    # One frame through every tier.
    def process(self, fr) -> None:
        t0 = time.perf_counter()
        res = self.perception(fr)
        fc = FrameContext(fr.camera_id, fr.frame_idx, fr.ts, fr.image, res.persons, res.objects)
        t1 = time.perf_counter()
        self.reid.on_frame(fc)
        t2 = time.perf_counter()
        new_events = self.anomaly.on_frame(fc)
        for ev in new_events:
            self._new_event(ev, fr.image, res)
        for ev in self.anomaly.due_second_looks(fr.ts):
            self._after_tier2(ev)
        t3 = time.perf_counter()
        self.activity.observe_camera(fr.camera_id, fr.ts)
        self.activity.tick(fr.ts)
        self.analysis.tick(fr.ts)
        self.sim_time = fr.ts
        self.latest_ts[fr.camera_id] = fr.ts
        self.latest_frame_idx[fr.camera_id] = fr.frame_idx
        jpeg = self._render(fr, fc, res)
        t4 = time.perf_counter()
        with self.frame_cond:
            self.latest_jpeg[fr.camera_id] = jpeg
            self.latest_frame[fr.camera_id] = fr.image
            self.frame_cond.notify_all()
        lat = dict(res.latency_ms)
        lat.update({"reid": (t2 - t1) * 1000, "anomaly": (t3 - t2) * 1000, "render": (t4 - t3) * 1000, "total": (t4 - t0) * 1000})
        m = self.metrics
        for k, v in lat.items():
            m["latency_ms"][k] = round(0.9 * m["latency_ms"].get(k, v) + 0.1 * v, 2)
        m["frames"][fr.camera_id] += 1
        now = time.time()
        prev = self._fps_t.get(fr.camera_id)
        if prev:
            inst = 1.0 / max(1e-3, now - prev)
            m["fps"][fr.camera_id] = round(0.9 * m["fps"].get(fr.camera_id, inst) + 0.1 * inst, 2)
        self._fps_t[fr.camera_id] = now
        m["sim_time"] = fr.ts
        # Tracks go to the browser on every second processed frame of each camera. Counting
        # processed frames, not source frame numbers, matters: with a 30 fps source sampled every
        # sixth frame, every source frame number is odd and a parity test would never send.
        if m["frames"][fr.camera_id] % 2 == 1:
            self.ctx.bus.publish(
                "tracks",
                {
                    "camera_id": fr.camera_id,
                    "ts": fr.ts,
                    "frame_idx": fr.frame_idx,
                    "tracks": [{"local_track_id": o.local_track_id, "bbox": [round(v, 1) for v in o.bbox.as_list()], **fc.track_labels.get(o.local_track_id, {})} for o in res.persons],
                },
            )

    def _new_event(self, ev: Event, image: np.ndarray, res) -> None:
        ref = f"events/{ev.event_id}.jpg"
        img = image.copy()
        box = ev.payload.get("bbox")
        if box is None and ev.tracklet_ids:
            lt = ev.payload.get("local_track_id")
            for o in res.persons:
                if o.local_track_id == lt:
                    box = o.bbox.as_list()
        if box:
            cv2.rectangle(img, (int(box[0]) - 4, int(box[1]) - 4), (int(box[2]) + 4, int(box[3]) + 4), (40, 40, 230), 2)
        self.ctx.store.save_image(ref, img)
        ev.evidence_refs.append(ref)
        self._save_event(ev, "event")
        self.banner[ev.camera_id] = (ev.ts_start, f"{ev.kind.replace('_', ' ')} flagged", ev.severity.value)
        self.ctx.log.append("event_flagged", "anomaly", {"event_id": ev.event_id, "kind": ev.kind, "camera_id": ev.camera_id, "score": ev.score})

    def _save_event(self, ev: Event, topic: str) -> None:
        self.ctx.store.put("event", ev.event_id, ev, camera_id=ev.camera_id, ts=ev.ts_start, status=ev.status.value)
        self.ctx.bus.publish(topic, ev.model_dump(mode="json"))

    def _after_tier2(self, ev: Event) -> None:
        self.ctx.log.append("tier2", "anomaly", {"event_id": ev.event_id, "status": ev.status.value, "score": ev.score, "tier2": ev.payload.get("tier2")})
        if ev.status == EventStatus.confirmed:
            self._alert(ev, "Tier 2 confident")
            self._queue_case(ev.event_id)
        elif ev.status == EventStatus.escalated:
            self._queue_case(ev.event_id)
        self._save_event(ev, "event_update")
        self.metrics["queue"] = self._queued()

    def _alert(self, ev: Event, why: str) -> None:
        if ev.payload.get("alerted"):
            return
        ev.payload["alerted"] = True
        cam = self.cameras.get(ev.camera_id)
        alert = {"site_id": self.ctx.settings.site, "event_id": ev.event_id, "kind": ev.kind, "severity": ev.severity.value, "camera_id": ev.camera_id, "location": cam.location or cam.name if cam else ev.camera_id, "ts": ev.ts_start, "why": why}
        self.metrics["alerts"] += 1
        self.ctx.bus.publish("alert", alert)
        self.ctx.log.append("alert_sent", "live", alert)
        self.banner[ev.camera_id] = (ev.ts_start, f"ALERT {ev.kind.replace('_', ' ')}", ev.severity.value)

    # Tier 3.
    def _queue_case(self, event_id: str) -> None:
        if self.mode == "realtime":
            self.cases.put(("event", event_id))
        else:
            self._pending_cases.append(event_id)

    def _queued(self) -> int:
        return self.cases.qsize() if self.mode == "realtime" else len(self._pending_cases)

    def _case_ready(self, ev: Event, now: float) -> bool:
        """The people involved have left the camera and been identified, or 25 s of footage have
        passed since the event, whichever comes first. Both are read on the footage clock."""
        return now - ev.ts_end >= CASE_WAIT_FOOTAGE_S or all(self.ctx.store.get("tracklet", t) is not None for t in ev.tracklet_ids)

    def _run_ready_cases(self, now: float, force: bool = False) -> None:
        """Replay mode: run the waiting cases that are ready, in the order their events were queued."""
        if not self._pending_cases:
            return
        still = []
        for eid in self._pending_cases:
            ev = self.anomaly.events.get(eid)
            if ev is None:
                continue
            if force or self._case_ready(ev, now):
                try:
                    self.ctx.bus.publish("event_update", ev.model_dump(mode="json"))
                    self.run_case(event=ev)
                except Exception as e:  # one failing case must not stop playback; it is logged
                    self.ctx.log.append("case_error", "orchestrator", {"ref": eid, "error": f"{type(e).__name__}: {e}"})
            else:
                still.append(eid)
        self._pending_cases = still
        self.metrics["queue"] = len(still)

    def _case_worker(self) -> None:
        while True:
            kind, ref = self.cases.get()
            try:
                if kind == "event":
                    ev = self.anomaly.events.get(ref)
                    if ev is None:
                        continue
                    # Wait until the people involved have left the camera and been identified, so
                    # the agent investigates resolved identities rather than people still in view.
                    waited = 0.0
                    while self.running and not self._case_ready(ev, self.sim_time or 0) and waited < 30.0:
                        time.sleep(0.2)
                        waited += 0.2
                    self.ctx.bus.publish("event_update", ev.model_dump(mode="json"))
                    self.run_case(event=ev)
            except Exception as e:  # keep the worker alive whatever one case does
                self.ctx.log.append("case_error", "orchestrator", {"ref": ref, "error": f"{type(e).__name__}: {e}"})
            finally:
                self.cases.task_done()
                self.metrics["queue"] = self.cases.qsize()

    def run_case(self, event: Optional[Event] = None, question: Optional[str] = None):
        snap = event.model_dump(mode="json") if event else None
        # The same event always opens the same case, so a second run is comparable with the first.
        case = self.orchestrator.run(event=snap, question=question, case_id=stable_id("case", event.event_id) if event else None)
        doc = case.model_dump(mode="json")
        doc["event_snapshot"] = snap
        # Index cases on the footage clock, like events, so time windows line up for replayed footage.
        case_ts = event.ts_start if event else (self.sim_time or case.opened_at)
        doc["footage_ts"] = case_ts
        self.ctx.store.put("case", case.case_id, doc, camera_id=event.camera_id if event else None, ts=case_ts, status=case.verdict.value if case.verdict else None)
        self.metrics["cases"] += 1
        self.metrics["api_cost_usd"] = round(self.metrics["api_cost_usd"] + case.cost_usd, 5)
        self.ctx.bus.publish("case", doc)
        if event is not None:
            event.payload["case_id"] = case.case_id
            if event.status == EventStatus.escalated:
                event.status = {
                    Verdict.abnormal: EventStatus.resolved,
                    Verdict.normal: EventStatus.closed_normal,
                    Verdict.insufficient: EventStatus.insufficient,
                    Verdict.unknown_kind: EventStatus.unknown_kind,
                }.get(case.verdict, EventStatus.insufficient)
                if case.verdict == Verdict.abnormal:
                    if case.severity:
                        event.severity = case.severity
                    self._alert(event, "agent verdict abnormal")
            event.tier = 3
            self._save_event(event, "event_update")
        return case

    def ask(self, question: str):
        return self.run_case(question=question)

    def drain_cases(self, timeout: float = 300.0) -> None:
        """Finish every queued case: in replay mode run them now, in realtime mode wait for the worker."""
        self._run_ready_cases(self.sim_time or 0.0, force=True)
        t0 = time.time()
        while self.cases.unfinished_tasks and time.time() - t0 < timeout:
            time.sleep(0.1)

    def frame_for(self, target: str) -> Optional[np.ndarray]:
        ev = self.anomaly.events.get(target)
        if ev and ev.evidence_refs:
            return cv2.imread(str(self.ctx.store.evidence_path(ev.evidence_refs[0])))
        doc = self.ctx.store.get("tracklet", target)
        if doc and doc.get("thumb_ref"):
            return cv2.imread(str(self.ctx.store.evidence_path(doc["thumb_ref"])))
        return None

    def _description_for(self, camera_id: str, local_track_id: int) -> str:
        """A short description of the person on a track: the labelling run's text when it has one, else the colour terms."""
        tid = self.reid.tracklet_for(camera_id, local_track_id)
        if not tid:
            return ""
        if tid in self.descriptions:
            return self.descriptions[tid].replace("A person wearing ", "").rstrip(".")[:44]
        doc = self.ctx.store.get("tracklet", tid) or {}
        terms = (doc.get("attributes") or {}).get("appearance_terms") or {}
        up, low = (terms.get("upper") or [[None]])[0][0], (terms.get("lower") or [[None]])[0][0]
        return " and ".join(x for x in (f"{up} top" if up else "", f"{low} bottom" if low else "") if x)

    # Annotated frame for the operator wall.
    def _render(self, fr, fc: FrameContext, res) -> bytes:
        img = fr.image.copy()
        for o in res.persons:
            lab = fc.track_labels.get(o.local_track_id, {})
            gid = lab.get("global_id") or self.reid.track_to_gid.get((o.camera_id, o.local_track_id))
            text = lab.get("label") if lab.get("tentative") else (gid or "...")
            if gid and not lab.get("tentative"):
                text = gid
            col = id_colour(gid)
            b = [int(v) for v in o.bbox.as_list()]
            cv2.rectangle(img, (b[0], b[1]), (b[2], b[3]), col, 2)
            (tw, th), _ = cv2.getTextSize(text or "", cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
            cv2.rectangle(img, (b[0], b[1] - th - 6), (b[0] + tw + 6, b[1]), col, -1)
            cv2.putText(img, text or "", (b[0] + 3, b[1] - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (20, 20, 20), 1, cv2.LINE_AA)
            desc = self._description_for(o.camera_id, o.local_track_id)
            if desc:
                (dw, dh), _ = cv2.getTextSize(desc, cv2.FONT_HERSHEY_SIMPLEX, 0.4, 1)
                y = min(img.shape[0] - 4, b[3] + dh + 8)
                cv2.rectangle(img, (b[0], y - dh - 6), (b[0] + dw + 6, y), col, -1)
                cv2.putText(img, desc, (b[0] + 3, y - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (20, 20, 20), 1, cv2.LINE_AA)
        for ob in res.objects:
            b = [int(v) for v in ob.bbox.as_list()]
            cv2.rectangle(img, (b[0], b[1]), (b[2], b[3]), (0, 165, 255), 1)
        cam = self.cameras.get(fr.camera_id)
        stamp = _dt.datetime.fromtimestamp(fr.ts).strftime("%Y-%m-%d %H:%M:%S")
        cv2.rectangle(img, (0, 0), (img.shape[1], 22), (20, 20, 20), -1)
        cv2.putText(img, f"{fr.camera_id}  {cam.name if cam else ''}", (6, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (235, 235, 235), 1, cv2.LINE_AA)
        cv2.putText(img, stamp, (img.shape[1] - 150, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (235, 235, 235), 1, cv2.LINE_AA)
        bn = self.banner.get(fr.camera_id)
        if bn and fr.ts - bn[0] < 8:
            col = SEVERITY_BGR.get(bn[2], (40, 40, 230))
            cv2.rectangle(img, (0, img.shape[0] - 26), (img.shape[1], img.shape[0]), col, -1)
            cv2.putText(img, bn[1].upper(), (8, img.shape[0] - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
        mw = self.ctx.settings.live.stream_max_width
        if img.shape[1] > mw:
            img = cv2.resize(img, (mw, int(img.shape[0] * mw / img.shape[1])))
        ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), self.ctx.settings.live.stream_jpeg_quality])
        return buf.tobytes()

    def live_metrics(self) -> dict[str, Any]:
        tc = dict(self.anomaly.counters)
        tc["tier3"] = self.metrics["cases"]
        tc["alerts"] = self.metrics["alerts"]
        m = dict(self.metrics)
        m["frames"] = dict(m["frames"])
        m["tier_counts"] = tc
        m["escalation_rate"] = round(tc.get("escalated", 0) / max(1, tc.get("tier1", 0)), 3)
        m["reid"] = self.reid.status()
        m["search"] = self.search.status()
        m["running"] = self.running
        return m
