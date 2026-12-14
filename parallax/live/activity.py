"""The activity log: a periodic record per camera, whether or not anything happened.

Every ``window_seconds`` of footage, each camera gets one summary such as "4 people passed
(P1, P3, P5 and one unidentified), no anomaly detected", plus one entry per person with the
person id, camera, time and a link to the frame that shows them. The summary stores a hash of
its entries, so an entry altered later no longer matches its summary.

A summary is built from the stored tracklets and events of its camera and window when the window
closes, so it is the same however the footage reached the store (one run, a restart in the middle,
or the same recording played again).
"""

from __future__ import annotations

import hashlib
import json
from typing import Any

from parallax.core.schemas import ActivityEntry, ActivitySummary
from parallax.modules.base import TrackletData


class ActivityLog:
    def __init__(self, ctx, window_seconds: float = 300.0, grace_seconds: float = 8.0):
        self.ctx = ctx
        self.window = window_seconds
        self.grace = grace_seconds
        self.seen_windows: set[tuple[str, int]] = set()
        self.emitted: set[tuple[str, int]] = set()
        self.touched: set[tuple[str, int]] = set()  # windows seen since the last forced tick

    def _win(self, ts: float) -> int:
        return int(ts // self.window)

    def observe_camera(self, camera_id: str, ts: float) -> None:
        key = (camera_id, self._win(ts))
        self.seen_windows.add(key)
        self.touched.add(key)

    def on_tracklet(self, t: TrackletData) -> None:
        """A person decided after their window was summarised (they were still in view when it
        closed) is added by rebuilding that window's summary."""
        key = (t.record.camera_id, self._win(t.record.start_ts))
        if key in self.emitted:
            self._emit(*key)

    def on_event(self, ev: dict[str, Any]) -> None:
        """Kept for callers; events are read from the store like tracklets."""

    def tick(self, now: float, force: bool = False) -> list[ActivitySummary]:
        """Summarise the windows that have closed. ``force`` (the end of a recording) also rebuilds
        every window touched since the last forced tick from the final store, so merges and late
        decisions are included and the result does not depend on how the footage was played."""
        out = []
        for cam, w in sorted(self.seen_windows):
            if force:
                if (cam, w) in self.touched or (cam, w) not in self.emitted:
                    out.append(self._emit(cam, w))
                continue
            if (cam, w) in self.emitted or now < (w + 1) * self.window + self.grace:
                continue
            out.append(self._emit(cam, w))
        if force:
            self.touched = set()
        return out

    def _emit(self, cam: str, w: int) -> ActivitySummary:
        self.emitted.add((cam, w))
        # Everything comes from the store, the same source whatever happened before: a replay of
        # stored footage, a restart in the middle of the window, or a merge that changed an id.
        start, end = w * self.window, (w + 1) * self.window
        docs = [d for d in self.ctx.store.query("tracklet", camera_id=cam, ts_from=start, ts_to=end, limit=100_000, newest_first=False) if float(d["start_ts"]) < end]
        entries = [
            ActivityEntry(camera_id=cam, window_start=start, window_end=end, global_id=d.get("global_id"), tracklet_id=d["tracklet_id"], first_seen=float(d["start_ts"]), frame_ref=d.get("thumb_ref"))
            for d in sorted(docs, key=lambda d: (float(d["start_ts"]), d["tracklet_id"]))
        ]
        evdocs = [d for d in self.ctx.store.query("event", camera_id=cam, ts_from=start, ts_to=end, limit=10_000, newest_first=False) if float(d["ts_start"]) < end]
        events = [{"event_id": d["event_id"], "kind": d["kind"], "severity": d["severity"], "status": d["status"]} for d in sorted(evdocs, key=lambda d: (float(d["ts_start"]), d["event_id"]))]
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
