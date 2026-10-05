"""Module 2: long-term, open-set, multi-person re-identification.

One pseudonymous global id per person, across cameras and days. Per frame, every person crop is
embedded once. Per camera, tracks are cleaned into pure tracklets. When a tracklet closes it
joins a short assignment window; the window is then assigned jointly, each tracklet receives a
verdict (known, unknown, ambiguous) and the gallery is updated. A long stay in one camera (more
than ``max_tracklet_seconds``) is cut into chunks, so a person who sits in view still gets an id
and later chunks show that id outright. Before the first chunk is decided, a tentative
appearance-only label is shown so the operator sees ids live.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Optional

import cv2
import numpy as np

from parallax.core.schemas import IdentityVerdict, IdentityVerdictKind
from parallax.modules.base import FrameContext, Module, ToolSpec, TrackletData
from parallax.modules.reid.embedders import build_embedder
from parallax.modules.reid.gait import build_gait
from parallax.modules.reid.gallery import Gallery, _day
from parallax.modules.reid.tracklets import TrackletBuilder


def safe_ref(tracklet_id: str) -> str:
    return tracklet_id.replace(":", "_")


def crop(image: np.ndarray, box: list[float], pad: float = 0.05) -> np.ndarray:
    h, w = image.shape[:2]
    x1, y1, x2, y2 = box
    px, py = (x2 - x1) * pad, (y2 - y1) * pad
    x1, y1 = int(max(0, x1 - px)), int(max(0, y1 - py))
    x2, y2 = int(min(w, x2 + px)), int(min(h, y2 + py))
    if x2 <= x1 + 2 or y2 <= y1 + 2:
        return np.zeros((8, 4, 3), np.uint8)
    return image[y1:y2, x1:x2].copy()


class ReIDModule(Module):
    name = "reid"

    def load(self, ctx) -> None:
        self.ctx = ctx
        cfg = ctx.settings.reid
        self.cfg = cfg
        app_bundle = ctx.bundle_dir("reid", "appearance") if cfg.embedder != "histogram" else None
        gait_bundle = ctx.bundle_dir("reid", "gait")
        self.embedder = build_embedder(cfg.embedder, app_bundle)
        self.gait = build_gait(gait_bundle)
        calibration = dict(self.embedder.calibration)
        self.calibration_source = ("bundle" if self.embedder.name.startswith("onnx:") else "embedder default") if calibration else "config"
        if cfg.site_calibration and Path(cfg.site_calibration).exists():
            site_cal = json.loads(Path(cfg.site_calibration).read_text())
            if site_cal.get("embedder") in (None, self.embedder.name):
                calibration.update({k: v for k, v in site_cal.items() if k in ("tau_accept", "tau_reject", "margin_ambiguous", "camera_norm_lambda")})
                self.calibration_source = f"site:{cfg.site_calibration}"
        self.gallery = Gallery(cfg, self.gait, calibration)
        self.builder = TrackletBuilder(cfg, self.gait, ctx.settings.perception.sample_fps)
        self.pending: list[tuple[TrackletData, Optional[np.ndarray], float]] = []
        self.listeners: list = []  # callables receiving (TrackletData) after a verdict
        self.closed_count = 0
        self.stats = {"tracklets": 0, "known": 0, "unknown": 0, "ambiguous": 0, "purity_splits": 0, "merges": 0, "embed_ms": 0.0}
        self.live_labels: dict[tuple[str, int], dict[str, Any]] = {}
        self.track_to_gid: dict[tuple[str, int], str] = {}
        self.tracklet_gid: dict[str, str] = {}
        self._chunk_parent: dict[str, str] = {}
        self.last_segment: dict[tuple[str, int], str] = {}
        ctx.log.append("module_loaded", "reid", {"embedder": self.embedder.name, "gait": self.gait.name, "calibration_source": self.calibration_source, "calibration": {"tau_accept": self.gallery.tau_accept, "tau_reject": self.gallery.tau_reject, "margin": self.gallery.margin}})

    # Tier 1, every frame.
    def on_frame(self, fc: FrameContext) -> list:
        now = fc.ts
        closed = []
        if fc.persons:
            crops = [crop(fc.image, o.bbox.as_list()) for o in fc.persons]
            t0 = time.perf_counter()
            embs = self.embedder.embed(crops)
            self.stats["embed_ms"] = (time.perf_counter() - t0) * 1000
            split = self.builder.update(fc.persons, crops, embs)
            self.stats["purity_splits"] += len(split)
            closed += split
        closed += self.builder.expire(now, self.ctx.settings.perception.track_lost_seconds + 0.5, fc.camera_id)
        for seg in closed:
            self._close(seg, now)
        self._maybe_assign(now)
        self._live_labels(fc)
        return []

    def tracklet_for(self, camera_id: str, local_track_id: int) -> Optional[str]:
        """The tracklet id currently or most recently used by a local track."""
        seg = self.builder.active.get((camera_id, local_track_id))
        if seg is not None:
            return seg.tracklet_id
        return self.last_segment.get((camera_id, local_track_id))

    def _close(self, seg, now: float) -> None:
        self.last_segment[(seg.camera_id, seg.local_track_id)] = seg.tracklet_id
        if seg.prev_tracklet:
            self._chunk_parent[seg.tracklet_id] = seg.prev_tracklet
        t = self.builder.finalize(seg)
        if t is None:
            return
        app = self.gallery.normalise(t.appearance, t.record.camera_id) if t.appearance is not None else None
        self.pending.append((t, app, now))

    def _maybe_assign(self, now: float, force: bool = False) -> None:
        if not self.pending:
            return
        oldest = min(p[2] for p in self.pending)
        if not force and now - oldest < self.cfg.assignment_window_seconds:
            return
        batch = [(t, app) for t, app, _ in self.pending]
        self.pending = []
        # A chunk that continues a decided chunk of the same stay is the same person on the same
        # track (a track swap is caught earlier by the purity check), so it inherits that id
        # rather than being matched against the gallery again, which could relabel one person.
        inherited = {i: self._inherited_gid(t.record.tracklet_id) for i, (t, _) in enumerate(batch)}
        fresh = [i for i, gid in inherited.items() if not gid or gid not in self.gallery.ids]
        fresh_verdicts = iter(self.gallery.assign([batch[i] for i in fresh]) if fresh else [])
        verdicts = []
        for i, (t, _) in enumerate(batch):
            if i in fresh:
                verdicts.append(next(fresh_verdicts))
            else:
                parent = self._chunk_parent[t.record.tracklet_id]
                verdicts.append(IdentityVerdict(tracklet_id=t.record.tracklet_id, verdict=IdentityVerdictKind.known, global_id=inherited[i], score=1.0, reason=f"continues {parent} in the same camera"))
        for (t, app), v in zip(batch, verdicts):
            r = t.record
            thumb_ref = None
            if t.crops:
                thumb_ref = f"thumbs/{safe_ref(r.tracklet_id)}.jpg"
                self.ctx.store.save_image(thumb_ref, cv2.resize(t.crops[0], (64, 128)))
            day = _day(r.start_ts)
            if v.verdict == IdentityVerdictKind.unknown:
                ident = self.gallery.new_identity(r.start_ts)
                self.gallery.absorb(ident, t, app, day, thumb_ref)
                v.global_id = ident.gid
            elif v.verdict == IdentityVerdictKind.known:
                ident = self.gallery.ids[v.global_id]
                self.gallery.absorb(ident, t, app, day, thumb_ref)
            r.global_id = v.global_id
            r.verdict = v.verdict
            r.thumb_ref = thumb_ref
            r.attributes.update({"identity": v.model_dump(mode="json")})
            self.stats["tracklets"] += 1
            self.stats[v.verdict.value] += 1
            if v.global_id:
                self.track_to_gid[(r.camera_id, r.local_track_id)] = v.global_id
                self.tracklet_gid[r.tracklet_id] = v.global_id
            self.ctx.store.put("tracklet", r.tracklet_id, r, camera_id=r.camera_id, ts=r.start_ts, global_id=r.global_id, status=r.verdict.value)
            # The box of every sampled frame, so a footage clip can later draw who was where.
            self.ctx.store.put(
                "track_boxes",
                r.tracklet_id,
                {"tracklet_id": r.tracklet_id, "camera_id": r.camera_id, "ts": [round(x, 3) for x in t.timestamps], "boxes": [[round(v, 1) for v in b] for b in t.boxes]},
                camera_id=r.camera_id,
                ts=r.start_ts,
            )
            if app is not None:
                self.ctx.store.add_vector("reid_tracklet", r.tracklet_id, app, owner=r.global_id, camera_id=r.camera_id, ts=r.start_ts)
            self.ctx.log.append(
                "reid_verdict",
                "reid",
                {"tracklet_id": r.tracklet_id, "verdict": v.verdict.value, "global_id": v.global_id, "score": round(v.score, 4), "margin": round(v.margin, 4), "route": v.channels.route, "candidates": v.candidates[:3]},
            )
            for fn in self.listeners:
                fn(t)
        self.closed_count += len(batch)
        merges = self.gallery.merge_provisional()
        for keep, gone, sim in merges:
            self.stats["merges"] += 1
            for doc in self.ctx.store.query("tracklet", global_id=gone, limit=10000):
                doc["global_id"] = keep
                doc.setdefault("attributes", {})["merged_from"] = gone
                self.ctx.store.put("tracklet", doc["tracklet_id"], doc, camera_id=doc["camera_id"], ts=doc["start_ts"], global_id=keep, status=doc.get("verdict"))
            for k, gid in list(self.track_to_gid.items()):
                if gid == gone:
                    self.track_to_gid[k] = keep
            for k, gid in list(self.tracklet_gid.items()):
                if gid == gone:
                    self.tracklet_gid[k] = keep
            self.ctx.log.append("reid_merge", "reid", {"kept": keep, "absorbed": gone, "similarity": sim})
        for ident in self.gallery.ids.values():
            doc = ident.to_doc()
            self.ctx.store.put("identity", ident.gid, doc, ts=ident.first_ts, global_id=ident.gid, status="provisional" if ident.provisional else "confirmed")
        for gone in [g for _, g, _ in merges]:
            self.ctx.store.put("identity", gone, {"global_id": gone, "merged_into": True}, global_id=gone, status="merged")
        self.ctx.bus.publish("identity", {"count": len(self.gallery.ids), "stats": dict(self.stats)})

    def _live_labels(self, fc: FrameContext) -> None:
        for o in fc.persons:
            key = (o.camera_id, o.local_track_id)
            seg = self.builder.active.get(key)
            label: dict[str, Any] = {"global_id": None, "label": "...", "verdict": None, "tentative": True}
            decided = self._decided_gid(seg) if seg is not None else None
            if decided:
                # An earlier chunk of this same stay already has a verdict; show that id outright.
                label = {"global_id": decided, "label": decided, "verdict": "known", "tentative": False}
            elif seg is not None:
                if seg.tentative is not None and fc.ts - seg.last_label_ts < self.cfg.live_label_interval_seconds:
                    label = seg.tentative
                else:
                    m = seg.mean_emb()
                    if m is not None and seg.clean_n >= 3:
                        app = self.gallery.normalise(m, o.camera_id, update=False)
                        best = self.gallery.best_match(app)
                        if best and best[1] >= self.gallery.tau_accept:
                            label = {"global_id": best[0], "label": f"{best[0]}?", "verdict": "known", "tentative": True}
                        else:
                            label = {"global_id": None, "label": "new?", "verdict": "unknown", "tentative": True}
                    seg.tentative, seg.last_label_ts = label, fc.ts
            fc.track_labels[o.local_track_id] = label

    def _inherited_gid(self, tracklet_id: str) -> Optional[str]:
        prev = self._chunk_parent.get(tracklet_id)
        while prev:
            if prev in self.tracklet_gid:
                return self.tracklet_gid[prev]
            prev = self._chunk_parent.get(prev)
        return None

    def _decided_gid(self, seg) -> Optional[str]:
        """The id of the closest earlier chunk of this stay that has been assigned, if any."""
        prev = seg.prev_tracklet
        while prev:
            if prev in self.tracklet_gid:
                return self.tracklet_gid[prev]
            prev = self._chunk_parent.get(prev)
        return None

    def flush(self, now: float) -> None:
        for seg in self.builder.flush():
            self._close(seg, now)
        self._maybe_assign(now, force=True)

    # Orchestrator tools.
    def tools(self) -> list[ToolSpec]:
        return [
            ToolSpec(
                "m2_who_is_it",
                "Module 2. Given a tracklet id, return the person's pseudonymous global id, the verdict (known, unknown or ambiguous), the score, margin, which channel carried the decision, and the closest candidates.",
                {"type": "object", "properties": {"tracklet_id": {"type": "string"}}, "required": ["tracklet_id"]},
                self.tool_who_is_it,
                "reid",
            ),
            ToolSpec(
                "m2_where_else",
                "Module 2. List every sighting of a global id across cameras and days, in time order, optionally within a time range (unix seconds).",
                {"type": "object", "properties": {"global_id": {"type": "string"}, "ts_from": {"type": "number"}, "ts_to": {"type": "number"}}, "required": ["global_id"]},
                self.tool_where_else,
                "reid",
            ),
            ToolSpec(
                "m2_who_was_near",
                "Module 2. List the people (tracklets with their global ids) seen on a camera within a number of seconds of a time.",
                {"type": "object", "properties": {"camera_id": {"type": "string"}, "ts": {"type": "number"}, "seconds": {"type": "number"}}, "required": ["camera_id", "ts"]},
                self.tool_who_was_near,
                "reid",
            ),
        ]

    def tool_who_is_it(self, tracklet_id: str) -> dict[str, Any]:
        doc = self.ctx.store.get("tracklet", tracklet_id)
        if not doc:
            seg = next((sg for sg in self.builder.active.values() if sg.tracklet_id == tracklet_id), None)
            if seg is not None:
                tent = seg.tentative or {}
                text = f"Tracklet {tracklet_id} is still in view on {seg.camera_id}; its identity is decided when the person leaves (tentative label {tent.get('label', 'none')})."
                return {"result": {"status": "in_view", "tentative": tent}, "claims": [{"text": text, "topic": f"in_view:{tracklet_id}", "confidence": 1.0, "direct_data": True, "evidence_refs": []}]}
            if any(p[0].record.tracklet_id == tracklet_id for p in self.pending):
                return {"result": {"status": "pending_assignment"}, "claims": []}
            return {"result": {"error": f"no tracklet {tracklet_id}"}, "claims": []}
        idv = doc.get("attributes", {}).get("identity", {})
        gid = doc.get("global_id")
        verdict = doc.get("verdict")
        text = (
            f"Tracklet {tracklet_id} on {doc['camera_id']} is {gid} (verdict {verdict}, score {idv.get('score', 0):.2f}, route {idv.get('channels', {}).get('route')})."
            if gid
            else f"Tracklet {tracklet_id} on {doc['camera_id']} has no confirmed identity (verdict {verdict}); closest candidates {idv.get('candidates', [])[:3]}."
        )
        return {
            "result": {"tracklet": {k: doc[k] for k in ("tracklet_id", "camera_id", "start_ts", "end_ts", "global_id", "verdict")}, "identity": idv},
            "claims": [{"text": text, "topic": f"identity:{tracklet_id}={gid}", "confidence": float(idv.get("score", 0.5)), "direct_data": True, "evidence_refs": [doc["thumb_ref"]] if doc.get("thumb_ref") else []}],
        }

    def tool_where_else(self, global_id: str, ts_from: Optional[float] = None, ts_to: Optional[float] = None) -> dict[str, Any]:
        docs = self.ctx.store.query("tracklet", global_id=global_id, ts_from=ts_from, ts_to=ts_to, limit=200, newest_first=False)
        sightings = [{"tracklet_id": d["tracklet_id"], "camera_id": d["camera_id"], "start_ts": d["start_ts"], "end_ts": d["end_ts"]} for d in docs]
        claims = []
        if sightings:
            path = " then ".join(f"{s['camera_id']} at {_fmt(s['start_ts'])}" for s in sightings[:12])
            claims.append({"text": f"{global_id} was seen {len(sightings)} times: {path}.", "topic": f"trajectory:{global_id}", "confidence": 1.0, "direct_data": True, "evidence_refs": [d["thumb_ref"] for d in docs[:6] if d.get("thumb_ref")]})
        else:
            claims.append({"text": f"No sightings of {global_id} in the requested range.", "topic": f"trajectory:{global_id}", "confidence": 1.0, "direct_data": True, "evidence_refs": []})
        return {"result": {"global_id": global_id, "sightings": sightings}, "claims": claims}

    def tool_who_was_near(self, camera_id: str, ts: float, seconds: float = 30.0) -> dict[str, Any]:
        docs = self.ctx.store.query("tracklet", camera_id=camera_id, ts_from=ts - seconds - 600, ts_to=ts + seconds, limit=500)
        near = [d for d in docs if d["start_ts"] <= ts + seconds and d["end_ts"] >= ts - seconds]
        people = [{"tracklet_id": d["tracklet_id"], "global_id": d.get("global_id"), "start_ts": d["start_ts"], "end_ts": d["end_ts"], "verdict": d.get("verdict")} for d in near]
        text = f"{len(people)} {'person was' if len(people) == 1 else 'people were'} on {camera_id} within {int(seconds)} s of {_fmt(ts)}: " + ", ".join(p["global_id"] or "unidentified" for p in people) + "."
        return {"result": {"people": people}, "claims": [{"text": text, "topic": f"near:{camera_id}:{int(ts)}", "confidence": 1.0, "direct_data": True, "evidence_refs": [d["thumb_ref"] for d in near if d.get("thumb_ref")][:6]}]}

    def status(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "embedder": self.embedder.name,
            "gait": self.gait.name,
            "identities": len(self.gallery.ids),
            "thresholds": {"tau_accept": self.gallery.tau_accept, "tau_reject": self.gallery.tau_reject, "margin": self.gallery.margin},
            **self.stats,
        }


def _fmt(ts: float) -> str:
    import datetime as _dt

    return _dt.datetime.fromtimestamp(ts).strftime("%d %b %H:%M:%S")
