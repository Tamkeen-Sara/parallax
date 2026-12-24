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

import hashlib
import json
import re
import time
from pathlib import Path
from typing import Any, Optional

import cv2
import numpy as np

from parallax.core.schemas import IdentityVerdict, IdentityVerdictKind
from parallax.core.sitetime import local
from parallax.modules.base import FrameContext, Module, ToolSpec, TrackletData
from parallax.modules.reid.consolidate import Seen, assign_unassigned, find_merges
from parallax.modules.reid.embedders import build_embedder
from parallax.modules.reid.gait import build_gait
from parallax.modules.reid.gallery import Gallery, _day
from parallax.modules.reid.replay_match import best_repeat
from parallax.modules.reid.tracklets import TrackletBuilder
from parallax.spatial.transitions import TransitPrior


def safe_ref(tracklet_id: str) -> str:
    return tracklet_id.replace(":", "_")


MAX_STRIP = 8  # crops kept per tracklet for playback in the review screen


def inherit_fit(outfits: list, app) -> float:
    """How well a chunk's appearance fits an identity: its best cosine against the identity's outfit vectors.

    Returns 1.0 when there is nothing to compare, so a missing vector never blocks inheriting.
    """
    if app is None or not outfits:
        return 1.0
    return max(float(o.vec @ app) for o in outfits)


def _spread(items: list, n: int) -> list:
    """At most n items spread evenly over the list, keeping the first and the last."""
    if len(items) <= n:
        return list(items)
    step = (len(items) - 1) / (n - 1)
    return [items[round(i * step)] for i in range(n)]


def crop(image: np.ndarray, box: list[float], pad: float = 0.05) -> np.ndarray:
    h, w = image.shape[:2]
    x1, y1, x2, y2 = box
    px, py = (x2 - x1) * pad, (y2 - y1) * pad
    x1, y1 = int(max(0, x1 - px)), int(max(0, y1 - py))
    x2, y2 = int(min(w, x2 + px)), int(min(h, y2 + py))
    if x2 <= x1 + 2 or y2 <= y1 + 2:
        return np.zeros((8, 4, 3), np.uint8)
    return image[y1:y2, x1:x2].copy()


def evidence_crop(image: np.ndarray, max_height: int) -> np.ndarray:
    """A person picture for review: its own shape kept, shrunk to ``max_height`` if taller, never enlarged.

    Squashing every crop to a fixed small size threw away detail a reviewer needs to tell two people
    apart, and stretched short crops out of shape. Enlarging adds no detail, so a small crop is kept
    as it is and the screen scales it.
    """
    h, w = image.shape[:2]
    if max_height <= 0 or h <= max_height:
        return image
    scale = max_height / h
    return cv2.resize(image, (max(1, round(w * scale)), max_height), interpolation=cv2.INTER_AREA)



def frame_faces(fc) -> Optional[list]:
    """The face channel of a frame as one (unit vector, score) pair or None per person, or None when
    the frame carries no face records at all (no face channel, or nobody's face was found)."""
    rec = (fc.channels or {}).get("face")
    if not rec:
        return None
    out: list = [None] * len(fc.persons)
    scores = rec.get("scores") or [1.0] * len(rec["rows"])
    for row, vec, score in zip(rec["rows"], rec["vecs"], scores):
        if 0 <= int(row) < len(out):
            v = np.asarray(vec, np.float32)
            out[int(row)] = (v / max(float(np.linalg.norm(v)), 1e-9), float(score))
    return out


class ReIDModule(Module):
    name = "reid"

    def load(self, ctx) -> None:
        self.ctx = ctx
        cfg = ctx.settings.reid
        self.cfg = cfg
        gait_bundle = ctx.bundle_dir("reid", "gait")
        if ctx.settings.perception.cache:
            # Appearance embeddings were computed with the perception cache; use the same model's
            # calibration, read from the registry by the version the cache records.
            from parallax.perception.cache import CachedEmbedder, load_cache

            cache = load_cache(ctx.settings.perception.cache)
            version = cache.meta.get("appearance")
            bdir = ctx.registry.resolve("reid", "appearance", version) if version else None
            cal_p = Path(bdir) / "calibration.json" if bdir else None
            self.embedder = CachedEmbedder(cache, json.loads(cal_p.read_text()) if cal_p and cal_p.exists() else {})
            self.embedder.owner = self
        else:
            app_bundle = ctx.bundle_dir("reid", "appearance") if cfg.embedder != "histogram" else None
            self.embedder = build_embedder(cfg.embedder, app_bundle)
        self.gait = build_gait(gait_bundle)
        if cfg.gait_memo and hasattr(self.gait, "memo"):
            from parallax.modules.reid.gait import GaitMemo

            self.gait.memo = GaitMemo(cfg.gait_memo, self.gait.name, record=cfg.gait_memo_record)
            if self.gait.memo.ignored_reason:
                ctx.log.append("gait_memo_ignored", "reid", {"path": cfg.gait_memo, "reason": self.gait.memo.ignored_reason})
        calibration = dict(self.embedder.calibration)
        self.calibration_source = ("bundle" if self.embedder.name.startswith("onnx:") else "embedder default") if calibration else "config"
        if cfg.site_calibration and Path(cfg.site_calibration).exists():
            site_cal = json.loads(Path(cfg.site_calibration).read_text())
            if site_cal.get("embedder") in (None, self.embedder.name):
                calibration.update({k: v for k, v in site_cal.items() if k in ("tau_accept", "tau_reject", "margin_ambiguous", "camera_norm_lambda", "gait_weight_max", "face_weight_max", "face_veto", "face_veto_min",
                                                                   "seat_prior_bonus", "seat_prior_iou", "seat_prior_gap_seconds", "seat_prior_min_score",
                                                                   "seat_prior_cameras", "same_camera_overlap_tolerance_seconds",
                                                                   "enrol_min_seconds", "enrol_min_cameras", "topology_links",
                                                                   "topology_indirect_min_seconds", "topology_bonus", "topology_min_score")})
                self.calibration_source = f"site:{cfg.site_calibration}"
            # A learned gait encoder's score mapping applies only to the encoder it was fitted for.
            if self.gait.calibratable and "gait_centre" in site_cal and site_cal.get("gait") == self.gait.name:
                self.gait.set_calibration(site_cal["gait_centre"], site_cal["gait_scale"])
        self.gallery = Gallery(cfg, self.gait, calibration)
        sp = ctx.settings.spatial
        self.gallery.transit = TransitPrior.load(sp.transitions_file, sp.transition_slack_s)
        if self.gallery.transit is not None:
            # The hash ties every later decision to the exact floors used, for replay.
            digest = hashlib.sha1(Path(sp.transitions_file).read_bytes()).hexdigest()[:16]  # type: ignore[arg-type]
            ctx.log.append("reid_transit_prior", "reid", {"file": sp.transitions_file, "sha1": digest, "pairs": len(self.gallery.transit.floors),
                                                          "slack_s": sp.transition_slack_s})
        self.seen: dict[str, Seen] = {}  # every decided tracklet with appearance, for consolidation
        # Latest end time of the tracklets stored before this run, per camera: a new tracklet can
        # only repeat stored footage if it starts before this.
        self._stored_until: dict[str, float] = {}
        self._replay_cache: dict[str, tuple[float, float, list[dict[str, Any]]]] = {}
        # Latest end time of the tracklets this run has stored, per camera (see start_replay_pass).
        self._written_until: dict[str, float] = {}
        restored = self._restore_gallery(ctx)
        self.builder = TrackletBuilder(cfg, self.gait, ctx.settings.perception.sample_fps)
        self.pending: list[tuple[TrackletData, Optional[np.ndarray], float]] = []
        self.listeners: list = []  # callables receiving (TrackletData) after a verdict
        self.decision_listeners: list = []  # callables receiving (tracklet, the logged decision), such as the alert engine
        self.closed_count = 0
        self.stats = {"tracklets": 0, "known": 0, "unknown": 0, "ambiguous": 0, "purity_splits": 0, "merges": 0, "embed_ms": 0.0}
        self.live_labels: dict[tuple[str, int], dict[str, Any]] = {}
        self.track_to_gid: dict[tuple[str, int], str] = {}
        self.tracklet_gid: dict[str, str] = {}
        self._chunk_parent: dict[str, str] = {}
        self.reserved: dict[str, str] = {}  # tracklet id to the id shown live before its verdict
        self._frames_seen: dict[tuple[str, int], int] = {}
        self._due: list[int] = []
        self.last_segment: dict[tuple[str, int], str] = {}
        self._last_consolidation: Optional[float] = None
        ctx.log.append("module_loaded", "reid", {"embedder": self.embedder.name, "gait": self.gait.name, "calibration_source": self.calibration_source, "calibration": {"tau_accept": self.gallery.tau_accept, "tau_reject": self.gallery.tau_reject, "margin": self.gallery.margin, "face_weight_max": self.gallery.face_weight_max}, "restored_identities": restored, "restored_tracklets": len(self.seen), "next_id_number": self.gallery.next_no})

    @staticmethod
    def _id_number(gid: Optional[str]) -> int:
        digits = str(gid or "")[1:]
        return int(digits) if str(gid or "").startswith("P") and digits.isdigit() else 0

    def _restore_gallery(self, ctx) -> int:
        """Reload identities, the companion graph and the id counter that an earlier run saved, so a
        restart carries on with the same people instead of starting again at P1. Returns how many
        identities were restored."""
        store = ctx.store
        identities = store.query("identity", limit=1_000_000)
        state = store.get("gallery_state", "reid")
        if not identities and state is None:
            return 0
        used = max((self._id_number(d.get("global_id")) for d in identities), default=0)
        tracklets = store.query("tracklet", limit=1_000_000)
        for d in tracklets:
            used = max(used, self._id_number(d.get("global_id")))
            cam, end = d.get("camera_id"), d.get("end_ts")
            if cam is not None and end is not None:
                self._stored_until[cam] = max(self._stored_until.get(cam, float("-inf")), float(end))
        self.gallery.restore(state, identities, store.query("companion_edge", limit=1_000_000), used)
        self._restore_intervals(tracklets)
        self._restore_seen(tracklets)
        return len(self.gallery.ids)

    def _restore_intervals(self, tracklets: list[dict[str, Any]]) -> None:
        """Replace each restored identity's interval list with the full one from its own
        tracklets (D-15). ``Identity.to_doc`` keeps only the most recent 200 intervals, to bound
        the document's size; ``Gallery.feasible`` needs every sighting to catch a transit
        infeasible match, so an identity with more sightings than that loses protection for its
        older ones on every restart. A long processing run restarted several times let exactly
        this happen: a later sighting was accepted against a transit-infeasible earlier one that
        had already rolled off the stored, truncated list."""
        by_gid: dict[str, list[tuple[float, float, str]]] = {}
        for d in tracklets:
            gid = d.get("global_id")
            if gid and d.get("verdict") in ("known", "unknown") and gid in self.gallery.ids:
                by_gid.setdefault(gid, []).append((float(d["start_ts"]), float(d["end_ts"]), d["camera_id"]))
        for gid, intervals in by_gid.items():
            self.gallery.ids[gid].intervals = sorted(intervals, key=lambda iv: iv[0])

    def _restore_seen(self, tracklets: list[dict[str, Any]]) -> None:
        """Rebuild the consolidation pool from the stored tracklets and their saved embeddings (the
        normalised vectors that ``_apply`` wrote to ``reid_tracklet``), so consolidation after a
        restart still compares against what was seen before it. The id comes from the tracklet
        document, which merges and consolidation keep current."""
        if not tracklets:
            return
        vecs = self.ctx.store.vectors("reid_tracklet")
        hours = float(self.cfg.restore_seen_hours)
        latest = max(float(d.get("end_ts") or d.get("start_ts") or 0.0) for d in tracklets)
        since = latest - hours * 3600.0 if hours > 0 else float("-inf")
        for d in sorted(tracklets, key=lambda d: (float(d.get("start_ts") or 0.0), str(d.get("tracklet_id")))):
            tid = d.get("tracklet_id")
            vec = vecs.get(tid)
            if vec is None or float(d.get("end_ts") or 0.0) < since:
                continue
            gid = d.get("global_id")
            self.seen[tid] = Seen(
                vec,
                d["camera_id"],
                float(d["start_ts"]),
                float(d["end_ts"]),
                gid if gid in self.gallery.ids else None,
                float((d.get("attributes") or {}).get("crop_quality", 1.0)),
            )

    # Footage played again.
    def _stored_tracks(self, camera_id: str, start: float, end: float) -> list[dict[str, Any]]:
        """Stored ``track_boxes`` of one camera that may overlap [start, end], cached by window."""
        cached = self._replay_cache.get(camera_id)
        if cached is None or start < cached[0] or end > cached[1]:
            lo, hi = start - 3600.0, end + 600.0  # a stay rarely lasts an hour; the window is reloaded when left
            docs = self.ctx.store.query("track_boxes", camera_id=camera_id, ts_from=lo, ts_to=hi, limit=100_000)
            cached = (lo, hi, docs)
            self._replay_cache[camera_id] = cached
        return [d for d in cached[2] if d.get("ts") and d["ts"][0] <= end and d["ts"][-1] >= start]

    def _repeat_of(self, camera_id: str, times: list[float], boxes: list[list[float]]) -> Optional[tuple[str, int]]:
        """The stored tracklet these boxes repeat, if the footage is being played again."""
        if not self.cfg.recognise_replays or not times or times[0] > self._stored_until.get(camera_id, float("-inf")):
            return None
        tol = 0.5 / max(0.1, float(self.ctx.settings.perception.sample_fps))
        return best_repeat(times, boxes, self._stored_tracks(camera_id, times[0], times[-1]), tol)

    def _replay_gid(self, tracklet_id: str) -> Optional[str]:
        doc = self.ctx.store.get("tracklet", tracklet_id)
        gid = (doc or {}).get("global_id")
        return gid if gid in self.gallery.ids else None

    def _apply_replay(self, t, original: str, frames: int) -> None:
        """A tracklet that repeats stored footage takes the stored tracklet's id. Nothing is stored
        again and the gallery learns nothing, because this observation is already in it."""
        r = t.record
        gid = self._replay_gid(original)
        if gid:
            self.track_to_gid[(r.camera_id, r.local_track_id)] = gid
            self.tracklet_gid[r.tracklet_id] = gid
        self.stats["replayed"] = self.stats.get("replayed", 0) + 1
        self.ctx.log.append("reid_replay_recognised", "reid", {"tracklet_id": r.tracklet_id, "repeats": original, "global_id": gid, "frames_matched": frames})

    def start_replay_pass(self) -> None:
        """The same recordings are about to play again, as on a looped replay. Everything this run
        has stored so far now counts as footage already seen, so each repeated person takes the id
        stored the first time instead of becoming a second sighting or a second person."""
        for cam, end in self._written_until.items():
            self._stored_until[cam] = max(self._stored_until.get(cam, float("-inf")), end)
        self._replay_cache.clear()
        self.ctx.log.append("reid_replay_pass", "reid", {"stored_until": {c: round(v, 3) for c, v in sorted(self._stored_until.items())}})

    # Tier 1, every frame.
    def on_frame(self, fc: FrameContext) -> list:
        now = fc.ts
        closed = []
        if fc.persons:
            crops = [crop(fc.image, o.bbox.as_list()) for o in fc.persons]
            # The appearance model is the main per-frame cost. A person's appearance barely changes
            # between consecutive sampled frames, so each track is embedded on every n-th frame of its
            # own; boxes and keypoints are still recorded on every frame.
            every = max(1, int(self.cfg.embed_every_n_frames))
            due = []
            for i, o in enumerate(fc.persons):
                key = (o.camera_id, o.local_track_id)
                n = self._frames_seen.get(key, 0)
                self._frames_seen[key] = n + 1
                if n % every == 0:
                    due.append(i)
            self._due = due
            t0 = time.perf_counter()
            got = self.embedder.embed([crops[i] for i in due]) if due else []
            embs: list = [None] * len(crops)
            for j, i in enumerate(due):
                embs[i] = got[j]
            self.stats["embed_ms"] = (time.perf_counter() - t0) * 1000
            split = self.builder.update(fc.persons, crops, embs, frame_faces(fc))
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
        # Footage played again is recognised first: those tracklets keep the stored id and are not
        # matched, because the gallery would rule out the stored person (already seen at this time).
        n_closed = len(batch)
        rest = []
        for t, app in batch:
            hit = self._repeat_of(t.record.camera_id, list(t.timestamps), [list(b) for b in t.boxes])
            if hit:
                self._apply_replay(t, *hit)
            else:
                rest.append((t, app))
        batch = rest
        # A chunk that continues a decided chunk of the same stay is the same person on the same
        # track (a track swap is caught earlier by the purity check), so it inherits that id
        # rather than being matched against the gallery again, which could relabel one person.
        inherited = {i: self._inherited_gid(t.record.tracklet_id) for i, (t, _) in enumerate(batch)}
        # Inheriting without a check trusts the tracker completely. When the tracker jumps from one
        # seated person to the next, every later chunk would carry the first person's id, so a chunk
        # whose appearance no longer fits the identity is sent to normal matching instead.
        floor = float(self.cfg.chunk_inherit_min_similarity)
        for i, (t, app) in enumerate(batch):
            gid = inherited[i]
            if floor > 0 and gid and gid in self.gallery.ids:
                fit = inherit_fit(self.gallery.ids[gid].outfits, app)
                if fit < floor:
                    inherited[i] = None
                    self.stats["chunk_inherit_refused"] = self.stats.get("chunk_inherit_refused", 0) + 1
                    self.ctx.log.append("reid_chunk_inherit_refused", "reid", {"tracklet_id": t.record.tracklet_id, "identity": gid, "similarity": round(fit, 4), "floor": floor})
        fresh = [batch[i] for i, gid in inherited.items() if not gid or gid not in self.gallery.ids]
        for i, (t, app) in enumerate(batch):
            if inherited[i] and inherited[i] in self.gallery.ids:
                parent = self._chunk_parent[t.record.tracklet_id]
                self._apply(t, app, IdentityVerdict(tracklet_id=t.record.tracklet_id, verdict=IdentityVerdictKind.known, global_id=inherited[i], score=1.0, reason=f"continues {parent} in the same camera"))
        # People still in view whose open chunk already carries an id count as seen there now.
        in_view: dict[str, list[tuple[str, float, float]]] = {}
        for seg in self.builder.active.values():
            gid = self._decided_gid(seg)
            if gid:
                in_view.setdefault(gid, []).append((seg.camera_id, seg.start_ts, seg.last_ts))
        self.gallery.in_view = in_view
        # Components are decided one after another and each enters the gallery before the next is
        # matched, so a person seen at once on two overlapping cameras can take one id on both.
        for comp in self.gallery.components(fresh):
            items = [fresh[k] for k in comp]
            for (t, app), v in zip(items, self.gallery.assign(items)):
                self._apply(t, app, v)
        self.closed_count += n_closed
        self._after_batch(now)

    def _apply(self, t, app, v: IdentityVerdict) -> None:
        """Record one verdict: update the gallery, the store, the event log and the listeners."""
        r = t.record
        thumb_ref = None
        if t.crops:
            thumb_ref = f"thumbs/{safe_ref(r.tracklet_id)}.jpg"
            self.ctx.store.save_image(thumb_ref, evidence_crop(t.crops[0], self.cfg.evidence_crop_height))
        # A short strip of the kept crops, so a reviewer can play the tracklet instead of judging one still.
        crop_refs = []
        for i, crop in enumerate(_spread(t.crops, MAX_STRIP)):
            ref = f"thumbs/{safe_ref(r.tracklet_id)}_f{i}.jpg"
            self.ctx.store.save_image(ref, evidence_crop(crop, self.cfg.evidence_crop_height))
            crop_refs.append(ref)
        r.crop_refs = crop_refs
        day = _day(r.start_ts)
        if v.verdict == IdentityVerdictKind.unknown:
            ident = self.gallery.new_identity(r.start_ts, self._reserved_for_tracklet(r.tracklet_id))
            self.gallery.absorb(ident, t, app, day, thumb_ref)
            v.global_id = ident.gid
        elif v.verdict == IdentityVerdictKind.known:
            ident = self.gallery.ids[v.global_id]
            self.gallery.absorb(ident, t, app, day, thumb_ref, learn=not v.companion_supported)
        r.global_id = v.global_id
        r.verdict = v.verdict
        r.thumb_ref = thumb_ref
        # The anchor and edge strength go to the event log only, never to the tracklet document that
        # the API serves, because a companion edge is not a statement operators should see.
        r.attributes.update({"identity": v.model_dump(mode="json", exclude={"companion"})})
        self.stats["tracklets"] += 1
        if v.companion_supported:
            self.stats["companion_supported"] = self.stats.get("companion_supported", 0) + 1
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
        self._written_until[r.camera_id] = max(self._written_until.get(r.camera_id, float("-inf")), float(r.end_ts))
        if app is not None:
            self.ctx.store.add_vector("reid_tracklet", r.tracklet_id, app, owner=r.global_id, camera_id=r.camera_id, ts=r.start_ts)
            self.seen[r.tracklet_id] = Seen(app, r.camera_id, r.start_ts, r.end_ts, v.global_id, float(r.attributes.get("crop_quality", 1.0)))
        decision = {"tracklet_id": r.tracklet_id, "verdict": v.verdict.value, "global_id": v.global_id, "score": round(v.score, 4), "margin": round(v.margin, 4), "route": v.channels.route, "candidates": v.candidates[:3], "reliability": v.reliability, "companion_supported": v.companion_supported, "companion": v.companion}
        self.ctx.log.append("reid_verdict", "reid", decision)
        self.gallery.note_decision(t, v)
        for fn in self.listeners:
            fn(t)
        for fn in self.decision_listeners:
            fn(t, decision)

    def _consolidate(self, now: float) -> list[tuple[str, str, float]]:
        """Revisit past decisions (see consolidate.py); returns the identity merges it made."""
        every = self.cfg.consolidate_every_seconds
        if every <= 0:
            return []
        if self._last_consolidation is None:
            self._last_consolidation = now
        if now - self._last_consolidation < every:
            return []
        self._last_consolidation = now
        accept = self.gallery.tau_accept
        assigned = assign_unassigned(self.gallery, self.seen, accept, self.cfg.consolidate_margin)
        for tid, gid, score in assigned:
            s = self.seen[tid]
            s.gid = gid
            ident = self.gallery.ids[gid]
            ident.intervals.append((s.start, s.end, s.camera_id))
            ident.sightings += 1
            ident.cameras.add(s.camera_id)
            ident.days.add(_day(s.start))
            self.tracklet_gid[tid] = gid
            doc = self.ctx.store.get("tracklet", tid)
            if doc:
                doc["global_id"], doc["verdict"] = gid, IdentityVerdictKind.known.value
                doc.setdefault("attributes", {})["consolidated"] = {"score": score, "ts": now}
                self.ctx.store.put("tracklet", tid, doc, camera_id=doc["camera_id"], ts=doc["start_ts"], global_id=gid, status=doc["verdict"])
            self.ctx.log.append("reid_consolidated", "reid", {"tracklet_id": tid, "global_id": gid, "score": score})
        merge_at = self.cfg.consolidate_merge if self.cfg.consolidate_merge is not None else accept
        merges = find_merges(self.gallery, self.seen, merge_at)
        for keep, gone, _ in merges:
            self.gallery._merge(self.gallery.ids[keep], self.gallery.ids[gone])
        self.stats["consolidated"] = self.stats.get("consolidated", 0) + len(assigned)
        return merges

    def _after_batch(self, now: float) -> None:
        merges = self.gallery.merge_provisional() + self._consolidate(now)
        for keep, gone, sim in merges:
            for s in self.seen.values():
                if s.gid == gone:
                    s.gid = keep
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
        for key, doc in self.gallery.companions.flush_dirty():
            if doc is None:
                self.ctx.store.delete("companion_edge", f"{key[0]}|{key[1]}")
            else:
                self.ctx.store.put("companion_edge", f"{key[0]}|{key[1]}", doc)
        for ident in self.gallery.ids.values():
            doc = ident.to_doc()
            self.ctx.store.put("identity", ident.gid, doc, ts=ident.first_ts, global_id=ident.gid, status="provisional" if ident.provisional else "confirmed")
        for keep, gone, _ in merges:
            self.ctx.store.put("identity", gone, {"global_id": gone, "merged_into": keep}, global_id=gone, status="merged")
        self.ctx.store.put("gallery_state", "reid", self.gallery.state_doc())
        self.ctx.bus.publish("identity", {"count": len(self.gallery.ids), "stats": dict(self.stats)})

    def _live_labels(self, fc: FrameContext) -> None:
        for o in fc.persons:
            key = (o.camera_id, o.local_track_id)
            seg = self.builder.active.get(key)
            label: dict[str, Any] = {"global_id": None, "label": "...", "verdict": None, "tentative": True}
            decided = self._decided_gid(seg) if seg is not None else None
            reserved = self._reserved_for(seg) if seg is not None else None
            if decided:
                # An earlier chunk of this same stay already has a verdict; show that id outright.
                label = {"global_id": decided, "label": decided, "verdict": "known", "tentative": False}
            elif seg is not None:
                if seg.tentative is not None and fc.ts - seg.last_label_ts < self.cfg.live_label_interval_seconds:
                    label = seg.tentative
                else:
                    label = self._live_replay(seg) or self._live_verdict(seg, o.camera_id, reserved, seg.tentative)
                    seg.tentative, seg.last_label_ts = label, fc.ts
            fc.track_labels[o.local_track_id] = label
        self._one_id_per_person(fc)

    def _one_id_per_person(self, fc: FrameContext) -> None:
        """Two people in one frame can never be the same person, so an id is shown on one box only.

        A decided id (an earlier chunk of the same stay) wins over a tentative one; between two
        tentative labels the track that has held its label longer keeps it. The other box shows
        "..." until its own evidence settles.
        """
        holders: dict[str, list[int]] = {}
        for tid, lab in fc.track_labels.items():
            if lab.get("global_id"):
                holders.setdefault(lab["global_id"], []).append(tid)
        for gid, tids in holders.items():
            if len(tids) < 2:
                continue

            def rank(tid: int) -> tuple:
                lab = fc.track_labels[tid]
                seg = self.builder.active.get((fc.camera_id, tid))
                return (not lab.get("tentative", True), seg.clean_n if seg is not None else 0)

            keep = max(tids, key=rank)
            for tid in tids:
                if tid != keep:
                    fc.track_labels[tid] = {"global_id": None, "label": "...", "verdict": None, "tentative": True}
                    seg = self.builder.active.get((fc.camera_id, tid))
                    if seg is not None and seg.tentative and seg.tentative.get("global_id") == gid:
                        seg.tentative = None

    def _live_replay(self, seg) -> Optional[dict[str, Any]]:
        """While footage is played again, show the stored id at once, so no new number is reserved."""
        if len(seg.ts) < 3:
            return None
        hit = self._repeat_of(seg.camera_id, seg.ts, seg.boxes)
        gid = self._replay_gid(hit[0]) if hit else None
        if not gid:
            return None
        return {"global_id": gid, "label": gid, "verdict": "known", "tentative": False}

    def _live_verdict(self, seg, camera_id: str, reserved: Optional[str], previous: Optional[dict[str, Any]]) -> dict[str, Any]:
        """The label for a person still in view, from the evidence gathered so far.

        The partial tracklet is scored against every identity exactly as the final decision scores
        it (both channels, reliability routing), not on appearance alone. A known id is shown only
        when it clears the accept threshold and leads the runner-up by the calibrated margin. A
        person who matches nobody gets a reserved new id. Otherwise the previous label stays, so
        the id on screen does not flicker on borderline evidence.
        """
        t = self.builder.finalize(seg, live=True) if seg.clean_n >= 3 else None
        if t is None:
            return previous or {"global_id": reserved, "label": reserved or "...", "verdict": "unknown" if reserved else None, "tentative": not reserved}
        app = self.gallery.normalise(t.appearance, camera_id, update=False) if t.appearance is not None else None
        scores = sorted(
            (self.gallery.score(t, app, ident).score, gid)
            for gid, ident in self.gallery.ids.items()
            if not self.gallery.too_far(ident, camera_id, t.record.start_ts, t.record.end_ts)
        )
        best = scores[-1] if scores else None
        second = scores[-2][0] if len(scores) > 1 else -1.0
        if best and best[0] >= self.gallery.tau_accept and best[0] - second >= self.gallery.margin:
            return {"global_id": best[1], "label": best[1], "verdict": "known", "tentative": True}
        if reserved:
            return {"global_id": reserved, "label": reserved, "verdict": "unknown", "tentative": False}
        twin = self._overlap_twin(seg)
        if twin:
            return {"global_id": twin, "label": twin, "verdict": "known", "tentative": True}
        if self.cfg.live_reserve_min_clean > 0 and seg.clean_n >= self.cfg.live_reserve_min_clean and (best is None or best[0] < self.gallery.tau_reject):
            # Clearly nobody the system knows: reserve the id this person will get, so the operator
            # sees a stable id now instead of "new?" until they leave.
            gid = self.gallery.reserve_gid()
            self.reserved[seg.tracklet_id] = gid
            return {"global_id": gid, "label": gid, "verdict": "unknown", "tentative": False}
        if previous and previous.get("global_id"):
            return previous
        return {"global_id": None, "label": "new?", "verdict": "unknown", "tentative": True}

    def _overlap_twin(self, seg) -> Optional[str]:
        """The id shown on the same person right now on an overlapping camera, if clearly them.

        A person who walks into a second camera while still in view of the first is not in the
        gallery yet (their first tracklet is still open), so the gallery alone would show them as
        new. The open tracks on overlapping cameras are compared on appearance instead.
        """
        mine = seg.mean_emb()
        if mine is None:
            return None
        taken = {s.tentative.get("global_id") for s in self.builder.active.values() if s.camera_id == seg.camera_id and s is not seg and s.tentative}
        sims = []
        for other in self.builder.active.values():
            gid = (other.tentative or {}).get("global_id")
            if not gid or gid in taken or not self.gallery.coexist(other.camera_id, seg.camera_id) or seg.last_ts - other.last_ts > 1.0:
                continue
            emb = other.mean_emb()
            if emb is not None:
                sims.append((float(mine @ emb), gid))
        sims.sort(reverse=True)
        if sims and sims[0][0] >= self.gallery.tau_accept and (len(sims) == 1 or sims[0][0] - sims[1][0] >= self.gallery.margin):
            return sims[0][1]
        return None

    def _reserved_for_tracklet(self, tracklet_id: str) -> Optional[str]:
        """The id reserved for this tracklet or for an earlier chunk of the same stay."""
        t: Optional[str] = tracklet_id
        seen: set[str] = set()
        while t and t not in seen:
            seen.add(t)
            if t in self.reserved:
                return self.reserved[t]
            t = self._chunk_parent.get(t)
        return None

    def _reserved_for(self, seg) -> Optional[str]:
        return self.reserved.get(seg.tracklet_id) or (self._reserved_for_tracklet(seg.prev_tracklet) if seg.prev_tracklet else None)

    def _inherited_gid(self, tracklet_id: str) -> Optional[str]:
        prev = self._chunk_parent.get(tracklet_id)
        seen: set[str] = set()
        while prev and prev not in seen:
            seen.add(prev)
            if prev in self.tracklet_gid:
                return self.tracklet_gid[prev]
            prev = self._chunk_parent.get(prev)
        return None

    def _decided_gid(self, seg) -> Optional[str]:
        """The id of the closest earlier chunk of this stay that has been assigned, if any."""
        prev = seg.prev_tracklet
        seen: set[str] = set()
        while prev and prev not in seen:
            seen.add(prev)
            if prev in self.tracklet_gid:
                return self.tracklet_gid[prev]
            prev = self._chunk_parent.get(prev)
        return None

    def flush(self, now: float) -> None:
        for seg in self.builder.flush():
            self._close(seg, now)
        self._maybe_assign(now, force=True)
        if self.cfg.consolidate_every_seconds > 0:
            # The end of a recording is a natural point to revisit the decisions once more.
            self._last_consolidation = now - self.cfg.consolidate_every_seconds
            self._after_batch(now)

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
                "Module 2. The trajectory of a person: every sighting across cameras and days in time order, and the route as the cameras visited one after another. global_id is a person id such as P51 or a teacher's name from the timetable (for example Dr. Moazam), optionally within a time range (unix seconds).",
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
        who, ids, note = self._resolve_person(global_id)
        if not ids:
            return {"result": {"query": global_id, "error": note}, "claims": [{"text": note, "topic": f"trajectory:{global_id}", "confidence": 1.0,
                                                                                "direct_data": True, "evidence_refs": []}]}
        docs = sorted((d for g in ids for d in self.ctx.store.query("tracklet", global_id=g, ts_from=ts_from, ts_to=ts_to, limit=5000, newest_first=False)),
                      key=lambda d: d["start_ts"])
        sightings = [{"tracklet_id": d["tracklet_id"], "camera_id": d["camera_id"], "start_ts": d["start_ts"], "end_ts": d["end_ts"]} for d in docs]
        route = visits(sightings)
        claims = []
        if sightings:
            cameras = sorted({s["camera_id"] for s in sightings})
            span = f"{_fmt(sightings[0]['start_ts'])} to {_fmt(sightings[-1]['end_ts'])}" if len(sightings) > 1 else _fmt(sightings[0]["start_ts"])
            path = " then ".join(f"{v['camera_id']} ({_fmt(v['start_ts'])} to {_fmt(v['end_ts'])})" for v in route[:12])
            more = f" and {len(route) - 12} more stops" if len(route) > 12 else ""
            text = (f"{who} was seen {len(sightings)} times across {len(cameras)} camera{'s' if len(cameras) != 1 else ''}, {span}. "
                    f"Route: {path}{more}. See the timeline below.")
            claims.append({
                "text": text,
                "topic": f"trajectory:{'+'.join(ids)}",
                "confidence": 1.0,
                "direct_data": True,
                "evidence_refs": [d["thumb_ref"] for d in docs[:6] if d.get("thumb_ref")],
                "detail": {"sightings": sightings[:500], "route": route},
            })
        else:
            claims.append({"text": f"No sightings of {who} in the requested range.", "topic": f"trajectory:{'+'.join(ids)}", "confidence": 1.0,
                           "direct_data": True, "evidence_refs": []})
        self.ctx.log.append("trajectory_asked", "reid", {"query": global_id, "ids": ids, "sightings": len(sightings), "stops": len(route)})
        return {"result": {"global_id": ids[0] if len(ids) == 1 else ids, "person": who, "sightings": sightings[:500], "route": route}, "claims": claims}

    def _resolve_person(self, query: str) -> tuple[str, list[str], str]:
        """The display name, the person ids and a note for a trajectory question. A person id is
        used as it is; any other text is read as a teacher's name and resolved through the teacher
        links (decision DEC-13), so only a timetable teacher can ever be found by name."""
        q = (query or "").strip()
        if re.fullmatch(r"[A-Za-z]{0,3}\d+", q):
            return q.upper(), [q.upper()], ""
        from parallax.analytics import teachers

        found = teachers.find_by_name(self.ctx, q)
        if found is None:
            return q, [], f"{q} is neither a person id nor a teacher named in the timetable."
        ids = sorted({d["global_id"] for d in found["people"]})
        names = ", ".join(found["teachers"])
        if not ids:
            return names, [], f"{names} is a timetable teacher but is not linked to any tracked person yet."
        return f"{names} ({', '.join(ids)})", ids, ""

    def tool_who_was_near(self, camera_id: str, ts: float, seconds: float = 30.0) -> dict[str, Any]:
        docs = self.ctx.store.query("tracklet", camera_id=camera_id, ts_from=ts - seconds - 600, ts_to=ts + seconds, limit=500)
        near = [d for d in docs if d["start_ts"] <= ts + seconds and d["end_ts"] >= ts - seconds]
        people = [{"tracklet_id": d["tracklet_id"], "global_id": d.get("global_id"), "start_ts": d["start_ts"], "end_ts": d["end_ts"], "verdict": d.get("verdict")} for d in near]
        # A long stay is stored as several chunks, so the sentence counts people, not tracklets.
        ids = sorted({p["global_id"] for p in people if p["global_id"]}, key=lambda g: (len(g), g))
        unknown = sum(1 for p in people if not p["global_id"])
        parts = []
        if ids:
            parts.append(f"{len(ids)} identified ({', '.join(ids)})")
        if unknown:
            parts.append(f"{unknown} {'sighting' if unknown == 1 else 'sightings'} without a confirmed identity")
        text = f"On {camera_id} within {int(seconds)} s of {_fmt(ts)}: " + (" and ".join(parts) if parts else "nobody was seen") + "."
        return {"result": {"people": people, "identified": ids, "unidentified_sightings": unknown}, "claims": [{"text": text, "topic": f"near:{camera_id}:{int(ts)}", "confidence": 1.0, "direct_data": True, "evidence_refs": [d["thumb_ref"] for d in near if d.get("thumb_ref")][:6]}]}

    def status(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "embedder": self.embedder.name,
            "gait": self.gait.name,
            "identities": len(self.gallery.ids),
            "thresholds": {"tau_accept": self.gallery.tau_accept, "tau_reject": self.gallery.tau_reject, "margin": self.gallery.margin},
            **self.stats,
        }


def visits(sightings: list[dict[str, Any]], gap_s: float = 600.0) -> list[dict[str, Any]]:
    """Consecutive sightings on one camera joined into one stop, so a trajectory reads as a route
    such as cr03 then ug01 then cr01. A new stop starts on another camera or after ``gap_s`` out of view."""
    out: list[dict[str, Any]] = []
    for s in sorted(sightings, key=lambda s: s["start_ts"]):
        last = out[-1] if out else None
        if last and last["camera_id"] == s["camera_id"] and s["start_ts"] - last["end_ts"] <= gap_s:
            last["end_ts"] = max(last["end_ts"], s["end_ts"])
            last["sightings"] += 1
        else:
            out.append({"camera_id": s["camera_id"], "start_ts": s["start_ts"], "end_ts": s["end_ts"], "sightings": 1})
    return out


def _fmt(ts: float) -> str:

    return local(ts).strftime("%d %b %H:%M:%S")
