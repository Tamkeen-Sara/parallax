"""The activity log: a periodic record per camera, whether or not anything happened.

Every ``window_seconds`` of footage, each camera gets one summary such as "4 people passed
(P1, P3, P5 and one unidentified), no anomaly detected", plus one entry per person with the
person id, camera, time and a link to the frame that shows them. The summary stores a hash of
its entries, so an entry altered later no longer matches its summary.
"""

from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from typing import Any

from parallax.core.schemas import ActivityEntry, ActivitySummary
from parallax.modules.base import TrackletData


class ActivityLog:
    def __init__(self, ctx, window_seconds: float = 300.0, grace_seconds: float = 8.0):
        self.ctx = ctx
        self.window = window_seconds
        self.grace = grace_seconds
        self.entries: dict[tuple[str, int], list[ActivityEntry]] = defaultdict(list)
        self.events: dict[tuple[str, int], list[dict[str, Any]]] = defaultdict(list)
        self.seen_windows: set[tuple[str, int]] = set()
        self.emitted: set[tuple[str, int]] = set()

    def _win(self, ts: float) -> int:
        return int(ts // self.window)

    def observe_camera(self, camera_id: str, ts: float) -> None:
        self.seen_windows.add((camera_id, self._win(ts)))

    def on_tracklet(self, t: TrackletData) -> None:
        r = t.record
        doc = self.ctx.store.get("tracklet", r.tracklet_id) or {}
        w = self._win(r.start_ts)
        self.entries[(r.camera_id, w)].append(
            ActivityEntry(
                camera_id=r.camera_id,
                window_start=w * self.window,
                window_end=(w + 1) * self.window,
                global_id=doc.get("global_id") or r.global_id,
                tracklet_id=r.tracklet_id,
                first_seen=r.start_ts,
                frame_ref=doc.get("thumb_ref") or r.thumb_ref,
            )
        )

    def on_event(self, ev: dict[str, Any]) -> None:
        self.events[(ev["camera_id"], self._win(ev["ts_start"]))].append({"event_id": ev["event_id"], "kind": ev["kind"], "severity": ev["severity"], "status": ev["status"]})

    def tick(self, now: float, force: bool = False) -> list[ActivitySummary]:
        out = []
        for cam, w in sorted(self.seen_windows):
            if (cam, w) in self.emitted:
                continue
            if not force and now < (w + 1) * self.window + self.grace:
                continue
            out.append(self._emit(cam, w))
        return out

    def _emit(self, cam: str, w: int) -> ActivitySummary:
        self.emitted.add((cam, w))
        entries = sorted(self.entries.get((cam, w), []), key=lambda e: e.first_seen)
        # Refresh identities: a merge after the entry was written may have changed the id.
        for e in entries:
            doc = self.ctx.store.get("tracklet", e.tracklet_id)
            if doc:
                e.global_id = doc.get("global_id")
        events = self.events.get((cam, w), [])
        ids = sorted({e.global_id for e in entries if e.global_id}, key=lambda g: int(g[1:]) if g[1:].isdigit() else 0)
        unidentified = sum(1 for e in entries if not e.global_id)
        persons = len(ids) + unidentified
        who = ", ".join(ids) + (f" and {unidentified} unidentified" if unidentified and ids else (f"{unidentified} unidentified" if unidentified else ""))
        people = f"{persons} {'person' if persons == 1 else 'people'} passed" + (f" ({who})" if who else "")
        if events:
            ev_text = "; ".join(f"{e['kind'].replace('_', ' ')} ({e['severity']}, {e['status'].replace('_', ' ')})" for e in events)
            text = f"{people}. {len(events)} event{'s' if len(events) > 1 else ''}: {ev_text}."
        else:
            text = f"{people}, no anomaly detected." if persons else "Nobody passed, no anomaly detected."
        detail = json.dumps([e.model_dump(mode="json") for e in entries], sort_keys=True)
        s = ActivitySummary(
            camera_id=cam,
            window_start=w * self.window,
            window_end=(w + 1) * self.window,
            persons=persons,
            events=len(events),
            text=text,
            detail_hash=hashlib.sha256(detail.encode()).hexdigest(),
            entries=entries,
        )
        sid = f"{cam}:{w}"
        self.ctx.store.put("activity", sid, s, camera_id=cam, ts=s.window_start)
        self.ctx.log.append("activity_summary", "activity", {"id": sid, "text": text, "detail_hash": s.detail_hash})
        self.ctx.bus.publish("activity", s.model_dump(mode="json"))
        return s

    def tool_who_passed(self, camera_id: str, ts_from: float, ts_to: float) -> dict[str, Any]:
        docs = self.ctx.store.query("tracklet", camera_id=camera_id, ts_from=ts_from - 600, ts_to=ts_to, limit=1000, newest_first=False)
        docs = [d for d in docs if d["end_ts"] >= ts_from and d["start_ts"] <= ts_to]
        ids = sorted({d.get("global_id") or "unidentified" for d in docs})
        text = f"{len(docs)} sightings on {camera_id} in the window: {', '.join(ids) if ids else 'nobody'}."
        return {
            "result": {"entries": [{"tracklet_id": d["tracklet_id"], "global_id": d.get("global_id"), "start_ts": d["start_ts"]} for d in docs]},
            "claims": [{"text": text, "topic": f"passed:{camera_id}:{int(ts_from)}", "confidence": 1.0, "direct_data": True, "evidence_refs": [d["thumb_ref"] for d in docs if d.get("thumb_ref")][:6]}],
        }
