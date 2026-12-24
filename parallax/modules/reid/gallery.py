"""Identity profiles, two-channel scoring with reliability routing, and joint assignment.

Scoring a tracklet against an identity combines two independent channels:

- Appearance: the best cosine similarity between the tracklet's aggregated embedding and any of
  the identity's stored outfits, after per-camera normalisation.
- Gait: similarity between gait descriptors.

The weights depend on how reliable each channel is for this tracklet (visibility, number of good
crops, walking length, keypoint confidence) and on the time since the identity was last seen.
Within a session, appearance dominates because clothes do not change. Across days, appearance is
down-weighted with a half-life and gait carries more of the decision. When neither channel is
reliable the system abstains instead of forcing a match.

Profiles are bounded: at most ``max_outfits`` outfits per person, near-duplicates merged, the
least recently matched outfit evicted. Memory stays small with thousands of people.

All tracklets that close within a short window are assigned together with the Hungarian
algorithm. Two tracklets that overlap in time can never take the same identity, and an identity
already seen somewhere else at an overlapping time is infeasible, because cameras do not overlap.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass, field
from typing import Any, Optional

import numpy as np
from scipy.optimize import linear_sum_assignment

from parallax.core.config import ReIDConfig
from parallax.core.schemas import ChannelScores, IdentityVerdict, IdentityVerdictKind
from parallax.core.sitetime import local


def count_visits(intervals: list[tuple[float, float, str]], gap_s: float = 60.0) -> int:
    """How many separate visits a person's tracklets represent, not how many tracklets.

    A long stay on one camera is cut into several tracklets by the tracker (see
    ``parallax.modules.reid.module``), so counting tracklets over-counts how many times a person
    was actually seen. Tracklets on the same camera less than ``gap_s`` apart are one visit; a
    change of camera or a longer gap starts a new one.
    """
    ordered = sorted(intervals, key=lambda iv: iv[0])
    visits = 0
    last_end: Optional[float] = None
    last_cam: Optional[str] = None
    for start, end, cam in ordered:
        if last_end is None or cam != last_cam or start - last_end > gap_s:
            visits += 1
        last_end = max(last_end or end, end)
        last_cam = cam
    return visits
from parallax.modules.base import TrackletData
from parallax.modules.reid.companion import (
    CompanionGraph,
    make_trace,
    shared_walking_seconds,
)
from parallax.modules.reid.embedders import l2n
from parallax.modules.reid.gait import GaitEncoder

INFEASIBLE = -1e6


@dataclass
class Outfit:
    vec: np.ndarray
    count: int
    first_ts: float
    last_ts: float


@dataclass
class Identity:
    gid: str
    created_ts: float
    provisional: bool = True
    outfits: list[Outfit] = field(default_factory=list)
    gait: Optional[np.ndarray] = None
    gait_count: int = 0
    face: Optional[np.ndarray] = None
    face_count: int = 0
    intervals: list[tuple[float, float, str]] = field(default_factory=list)
    sightings: int = 0
    cameras: set[str] = field(default_factory=set)
    days: set[str] = field(default_factory=set)
    thumb_ref: Optional[str] = None
    merged_from: list[str] = field(default_factory=list)
    # Where the person was last seen on each camera: camera id to (end time, box), for the seat prior.
    seats: dict[str, tuple[float, list[float]]] = field(default_factory=dict)

    @property
    def last_ts(self) -> float:
        return max((iv[1] for iv in self.intervals), default=self.created_ts)

    @property
    def first_ts(self) -> float:
        return min((iv[0] for iv in self.intervals), default=self.created_ts)

    def overlaps(self, start: float, end: float, tol: float = 0.5, camera_id: Optional[str] = None, coexist=None,
                 same_camera_tol: Optional[float] = None) -> bool:
        """Seen somewhere at an overlapping time, ignoring cameras that can see the same person at once.

        ``same_camera_tol`` (default ``tol``) is the overlap ignored on the same camera, where a
        track that flickers between two ids of one person makes their time spans overlap by a
        second or two without the two boxes ever being on screen together.
        """
        def tol_for(cam: str) -> float:
            return same_camera_tol if same_camera_tol is not None and cam == camera_id else tol

        return any(s < end - tol_for(cam) and start < e - tol_for(cam) and not (coexist and camera_id and coexist(cam, camera_id))
                   for s, e, cam in self.intervals)

    def to_doc(self) -> dict[str, Any]:
        return {
            "global_id": self.gid,
            "provisional": self.provisional,
            "created_ts": self.created_ts,
            "first_seen": self.first_ts,
            "last_seen": self.last_ts,
            "sightings": self.sightings,
            "cameras": sorted(self.cameras),
            "days": sorted(self.days),
            "outfits": len(self.outfits),
            "has_gait": self.gait is not None,
            "has_face": self.face is not None,
            "thumb_ref": self.thumb_ref,
            "merged_from": self.merged_from,
            "outfit_vectors": [o.vec.round(5).tolist() for o in self.outfits],
            "outfit_meta": [{"count": o.count, "first_ts": o.first_ts, "last_ts": o.last_ts} for o in self.outfits],
            "gait_vector": self.gait.round(5).tolist() if self.gait is not None else None,
            "gait_count": self.gait_count,
            "face_vector": self.face.round(5).tolist() if self.face is not None else None,
            "face_count": self.face_count,
            "intervals": self.intervals[-200:],
            "seats": {c: [round(e, 3), [round(v, 1) for v in b]] for c, (e, b) in self.seats.items()},
        }

    @classmethod
    def from_doc(cls, doc: dict[str, Any]) -> "Identity":
        """Rebuild an identity from the document written by ``to_doc``, so a restart keeps the profile."""
        vectors = doc.get("outfit_vectors") or []
        meta = doc.get("outfit_meta") or []
        outfits = [
            Outfit(np.asarray(v, dtype=np.float32), int(m.get("count", 1)), float(m.get("first_ts", 0.0)), float(m.get("last_ts", 0.0)))
            for v, m in zip(vectors, meta)
        ]
        gait = doc.get("gait_vector")
        face = doc.get("face_vector")
        return cls(
            gid=doc["global_id"],
            created_ts=float(doc.get("created_ts", 0.0)),
            provisional=bool(doc.get("provisional", True)),
            outfits=outfits,
            gait=np.asarray(gait, dtype=np.float32) if gait is not None else None,
            gait_count=int(doc.get("gait_count", 1 if gait is not None else 0)),
            face=np.asarray(face, dtype=np.float32) if face is not None else None,
            face_count=int(doc.get("face_count", 1 if face is not None else 0)),
            intervals=[(float(a), float(b), str(c)) for a, b, c in doc.get("intervals", [])],
            sightings=int(doc.get("sightings", 0)),
            cameras=set(doc.get("cameras", [])),
            days=set(doc.get("days", [])),
            thumb_ref=doc.get("thumb_ref"),
            merged_from=list(doc.get("merged_from", [])),
            seats={str(c): (float(v[0]), [float(x) for x in v[1]]) for c, v in (doc.get("seats") or {}).items()},
        )


@dataclass
class Scored:
    score: float
    channels: ChannelScores


class Gallery:
    def __init__(self, cfg: ReIDConfig, gait: GaitEncoder, calibration: Optional[dict[str, Any]] = None):
        self.cfg = cfg
        self.gait = gait
        cal = calibration or {}
        self.tau_accept = float(cal.get("tau_accept", cfg.tau_accept))
        self.tau_reject = float(cal.get("tau_reject", cfg.tau_reject))
        self.margin = float(cal.get("margin_ambiguous", cfg.margin_ambiguous))
        self.lam = float(cal.get("camera_norm_lambda", cfg.camera_norm_lambda))
        # The largest share gait may take of the decision: fitted at calibration when labelled
        # pairs with both channels exist, otherwise the configured value.
        self.gait_weight_max = float(cal.get("gait_weight_max", cfg.gait_weight_max))
        # The largest weight of the face channel: chosen at site calibration when the labelled
        # tracklets carry faces, otherwise the configured value (0 keeps the channel off).
        self.face_weight_max = float(cal.get("face_weight_max", cfg.face_weight_max))
        # The face veto: faces take no part in the score, but a tracklet is never matched to, and
        # two identities are never merged with, an identity whose face clearly differs from its own
        # (both sides have a face and the SFace cosine is below FACE_SAME_MIN). Chosen at site
        # calibration; off unless the calibration file turns it on.
        self.face_veto = bool(cal.get("face_veto", False))
        # The cosine below which two faces count as different people. OpenCV's SFace level by
        # default; a site calibration may set a stricter (lower) one when its faces are small.
        self.face_veto_min = float(cal.get("face_veto_min", FACE_SAME_MIN))
        # The seat prior (see seat_bonus): off unless the configuration or the calibration sets a bonus.
        self.seat_bonus_value = float(cal.get("seat_prior_bonus", cfg.seat_prior_bonus))
        self.seat_iou = float(cal.get("seat_prior_iou", cfg.seat_prior_iou))
        self.seat_gap_s = float(cal.get("seat_prior_gap_seconds", cfg.seat_prior_gap_seconds))
        self.seat_min_score = float(cal.get("seat_prior_min_score", cfg.seat_prior_min_score))
        self.seat_cameras = set(cal.get("seat_prior_cameras", cfg.seat_prior_cameras) or [])
        from parallax.modules.reid.topology import Topology

        self.topology = Topology(cal.get("topology_links", cfg.topology_links),
                                 float(cal.get("topology_indirect_min_seconds", cfg.topology_indirect_min_seconds)))
        self.topology_bonus_value = float(cal.get("topology_bonus", cfg.topology_bonus))
        self.topology_min_score = float(cal.get("topology_min_score", cfg.topology_min_score))
        self.enrol_min_s = float(cal.get("enrol_min_seconds", cfg.enrol_min_seconds))
        self.enrol_min_cameras = set(cal.get("enrol_min_cameras", cfg.enrol_min_cameras) or [])
        self.same_cam_tol = float(cal.get("same_camera_overlap_tolerance_seconds", cfg.same_camera_overlap_tolerance_seconds))
        self.ids: dict[str, Identity] = {}
        # Identities on screen right now through an open chunk that inherited their id, as
        # gid -> [(camera, start, last seen)]; set by the module before each assignment. A closed
        # interval list alone missed them, so a seated student whose current chunk was still open
        # could be matched to someone walking on the corridor at the same moment.
        self.in_view: dict[str, list[tuple[str, float, float]]] = {}
        self.next_no = 1
        self.cam_mean: dict[str, np.ndarray] = {}
        self.cam_n: dict[str, int] = {}
        self.group_of = {cam: i for i, group in enumerate(cfg.overlap_groups) for cam in group}
        self.zone_of = {cam: zone for zone, cams in cfg.zones.items() for cam in cams}
        self.companions = CompanionGraph(cfg)
        # Learned camera to camera transit floors (P3); None until a site has learned them.
        self.transit = None

    def too_far(self, ident: Identity, camera_id: str, start: float, end: float) -> bool:
        """The identity was in another zone too recently (or too soon after) to have walked here."""
        zone = self.zone_of.get(camera_id)
        if zone is None:
            return False
        gap = self.cfg.zone_transit_seconds
        for s, e, cam in ident.intervals:
            other = self.zone_of.get(cam)
            if other is not None and other != zone and max(0.0, start - e, s - end) < gap:
                return True
        return False

    def too_fast(self, ident: Identity, camera_id: str, start: float, end: float) -> bool:
        """The identity would have had to cross between two cameras faster than anyone was seen to,
        or faster than the site's camera topology allows. Where the topology links two cameras
        directly, its window replaces the learned or hand-written transit floor of that pair."""
        topo = self.topology if self.topology.active else None
        if self.transit is None and topo is None:
            return False
        for s, e, cam in ident.intervals:
            if cam == camera_id:
                continue
            if topo is not None and cam in topo.cameras and camera_id in topo.cameras:
                gap = start - e if start >= e else (s - end if s >= end else -1.0)
                if topo.too_fast(cam, camera_id, gap):
                    return True
                if topo.linked(cam, camera_id):
                    continue
            if self.transit is None:
                continue
            if start >= e and self.transit.impossible(cam, camera_id, start - e):
                return True
            if s >= end and self.transit.impossible(camera_id, cam, s - end):
                return True
        return False

    def transit_bonus(self, t: TrackletData, ident: Identity, raw: float) -> float:
        """Score added because the identity was last seen on a camera directly linked to this one,
        and the gap fits the link's transit window: someone who left a classroom and appears on the
        corridor a few seconds later. Only a candidate whose own score is already at least
        ``topology_min_score`` gets it, and it never overrides the feasibility check."""
        if self.topology_bonus_value <= 0 or raw < self.topology_min_score or not ident.intervals:
            return 0.0
        r = t.record
        s, e, cam = max(ident.intervals, key=lambda iv: iv[1])
        win = self.topology.window(cam, r.camera_id)
        if win is None:
            return 0.0
        gap = r.start_ts - e
        return self.topology_bonus_value if win[0] <= gap <= win[1] else 0.0

    def feasible(self, ident: Identity, camera_id: str, start: float, end: float) -> bool:
        """Whether this identity could be the person seen on ``camera_id`` between ``start`` and ``end``."""
        for cam, s, e in self.in_view.get(ident.gid, ()):
            if cam != camera_id and not self.coexist(cam, camera_id) and s < end - 0.5 and start < e - 0.5:
                return False
        return (not ident.overlaps(start, end, camera_id=camera_id, coexist=self.coexist, same_camera_tol=self.same_cam_tol)
                and not self.too_far(ident, camera_id, start, end)
                and not self.too_fast(ident, camera_id, start, end))

    def coexist(self, cam_a: str, cam_b: str) -> bool:
        """Two different cameras with overlapping views, where one person can appear on both at once."""
        g = self.group_of.get(cam_a)
        return cam_a != cam_b and g is not None and g == self.group_of.get(cam_b)

    # Per-camera normalisation, after the camera-bias study (ICLR 2025): subtract a share of each
    # camera's mean embedding so that the camera's own colour cast does not drive the match.
    def normalise(self, vec: np.ndarray, camera_id: str, update: bool = True) -> np.ndarray:
        if update:
            n = self.cam_n.get(camera_id, 0)
            m = self.cam_mean.get(camera_id)
            self.cam_mean[camera_id] = vec.copy() if m is None else (m * n + vec) / (n + 1)
            self.cam_n[camera_id] = n + 1
        if self.cam_n.get(camera_id, 0) < 5 or self.lam <= 0:
            return vec
        return l2n(vec - self.lam * self.cam_mean[camera_id])

    def faces_differ(self, a: Optional[np.ndarray], b: Optional[np.ndarray]) -> bool:
        """True when both faces exist and their SFace cosine says they are different people."""
        return a is not None and b is not None and len(a) == len(b) and float(a @ b) < self.face_veto_min

    def face_blocks(self, a: Optional[np.ndarray], b: Optional[np.ndarray]) -> bool:
        """Whether a face difference forbids a match or merge: with the face channel on or the veto set."""
        return (self.face_veto or self.face_weight_max > 0) and self.faces_differ(a, b)

    def seat_bonus(self, t: TrackletData, ident: Identity, raw: float) -> float:
        """Score added because this identity was last seen in the same seat of the same camera.

        In a classroom people sit still for most of an hour, and the tracker loses a seated
        student whenever someone walks in front or they lean behind a neighbour. The new track
        then starts where the old one ended, but its appearance score against the old identity
        can fall below the reject threshold (a different posture, a partly hidden body), and the
        student receives a second id. When the identity's last sighting on this camera ended at
        most ``seat_gap_s`` seconds before this tracklet starts, and its box there overlaps this
        tracklet's first boxes by ``seat_iou`` or more, the candidate gets ``seat_bonus_value``.
        The bonus is given only to a candidate whose own score is already at least
        ``seat_min_score``, so a seat never matches a stranger on its own, and it never makes a
        match that the feasibility check ruled out.
        """
        if self.seat_bonus_value <= 0 or raw < self.seat_min_score:
            return 0.0
        r = t.record
        if self.seat_cameras and r.camera_id not in self.seat_cameras:
            return 0.0
        seat = ident.seats.get(r.camera_id)
        if seat is None or not t.boxes:
            return 0.0
        end, box = seat
        gap = r.start_ts - end
        if gap < -0.5 or gap > self.seat_gap_s:
            return 0.0
        return self.seat_bonus_value if _box_iou(_seat_box(t.boxes, first=True), box) >= self.seat_iou else 0.0

    def score(self, t: TrackletData, app: Optional[np.ndarray], ident: Identity) -> Scored:
        r = t.record
        ch = ChannelScores()
        s_app = None
        if app is not None and ident.outfits:
            s_app = max(float(app @ o.vec) for o in ident.outfits)
        s_gait = None
        if t.gait is not None and ident.gait is not None and len(t.gait) == len(ident.gait):
            s_gait = self.gait.similarity(t.gait, ident.gait)
        s_face = None
        face = getattr(t, "face", None)
        if face is not None and ident.face is not None and len(face) == len(ident.face):
            s_face = float(face @ ident.face)
        dt_h = max(0.0, (r.start_ts - ident.last_ts) / 3600.0)
        w_t = 0.5 ** (dt_h / max(1e-3, self.cfg.routing_half_life_hours))
        a_w = (t.appearance_reliability * max(0.1, w_t)) if s_app is not None else 0.0
        g_w = (t.gait_reliability * self.gait_weight_max * (1.0 - 0.5 * w_t)) if s_gait is not None else 0.0
        # A face does not change with clothes, so unlike appearance its weight does not fade with
        # the time since the person was last seen. With face_weight_max at 0 the channel is off.
        f_w = (float(getattr(t, "face_reliability", 0.0)) * self.face_weight_max) if s_face is not None else 0.0
        ch.appearance, ch.gait, ch.face = s_app, s_gait, s_face
        total = a_w + g_w + f_w
        if total < 1e-3:
            ch.route = "abstain"
            return Scored(INFEASIBLE / 2, ch)
        fused = (a_w * (s_app or 0.0) + g_w * (s_gait or 0.0) + f_w * (s_face or 0.0)) / total
        ch.fused = fused
        ch.appearance_weight = a_w / total
        ch.gait_weight = g_w / total
        ch.face_weight = f_w / total
        if f_w > 0 and f_w >= max(a_w, g_w):
            ch.route = "face-led"
        else:
            ch.route = "appearance" if g_w + f_w == 0 else ("gait-led" if g_w > a_w else "appearance-led")
        return Scored(fused, ch)

    def state_doc(self) -> dict[str, Any]:
        """What the gallery keeps besides its identities: the id counter and the per-camera means."""
        return {
            "next_no": self.next_no,
            "cam_n": dict(self.cam_n),
            "cam_mean": {c: m.round(5).tolist() for c, m in self.cam_mean.items()},
        }

    def restore(self, state: Optional[dict[str, Any]], identities: list[dict[str, Any]], edges: list[dict[str, Any]], used_numbers: int = 0) -> None:
        """Load a saved gallery. ``used_numbers`` is the highest id number seen anywhere in the store
        (identities, merged identities, tracklets), so a number once shown to an operator is never
        handed to a different person, even if the saved counter lags behind."""
        for doc in identities:
            if doc.get("merged_into") or "outfit_vectors" not in doc:
                continue
            self.ids[doc["global_id"]] = Identity.from_doc(doc)
        state = state or {}
        self.cam_n = {c: int(n) for c, n in state.get("cam_n", {}).items()}
        self.cam_mean = {c: np.asarray(m, dtype=np.float32) for c, m in state.get("cam_mean", {}).items()}
        self.next_no = max(int(state.get("next_no", 1)), used_numbers + 1, 1)
        self.companions.restore(edges)

    def reserve_gid(self) -> str:
        """Take the next id number now, for a person on screen who is clearly new, without
        creating the identity. It is created with this id only if the closed tracklet's verdict is
        unknown; otherwise the number stays unused."""
        gid = f"P{self.next_no}"
        self.next_no += 1
        return gid

    def new_identity(self, ts: float, gid: Optional[str] = None) -> Identity:
        if gid is None or gid in self.ids:
            gid = f"P{self.next_no}"
            self.next_no += 1
        ident = Identity(gid=gid, created_ts=ts)
        self.ids[gid] = ident
        return ident

    def absorb(self, ident: Identity, t: TrackletData, app: Optional[np.ndarray], day: str, thumb_ref: Optional[str], learn: bool = True) -> None:
        """Add a tracklet to an identity. With ``learn`` false (a verdict that rested on the companion
        prior) the sighting is recorded but the appearance and gait profiles are left unchanged, so
        weak evidence never teaches the profile."""
        r = t.record
        if app is not None and learn:
            sims = [float(app @ o.vec) for o in ident.outfits]
            if sims and max(sims) >= self.cfg.outfit_merge_sim:
                o = ident.outfits[int(np.argmax(sims))]
                o.vec = l2n(o.vec * o.count + app)
                o.count += 1
                o.last_ts = r.end_ts
            else:
                ident.outfits.append(Outfit(app.copy(), 1, r.start_ts, r.end_ts))
                if len(ident.outfits) > self.cfg.max_outfits:
                    ident.outfits.sort(key=lambda o: o.last_ts)
                    ident.outfits.pop(0)
        if t.gait is not None and learn:
            w = t.gait_reliability
            if ident.gait is None:
                ident.gait = t.gait.copy()
                ident.gait_count = 1
            else:
                k = ident.gait_count
                ident.gait = (ident.gait * k + t.gait * w) / (k + w)
                ident.gait_count += 1
        face = getattr(t, "face", None)
        if face is not None and learn:
            if ident.face is None:
                ident.face, ident.face_count = face.copy(), 1
            else:
                ident.face = l2n(ident.face * ident.face_count + face)
                ident.face_count += 1
        ident.intervals.append((r.start_ts, r.end_ts, r.camera_id))
        if t.boxes:
            prev = ident.seats.get(r.camera_id)
            if prev is None or r.end_ts >= prev[0]:
                ident.seats[r.camera_id] = (r.end_ts, _seat_box(t.boxes, first=False))
        ident.sightings += 1
        ident.cameras.add(r.camera_id)
        ident.days.add(day)
        if ident.sightings >= 2:
            ident.provisional = False
        if thumb_ref and (ident.thumb_ref is None or t.appearance_reliability > 0.7):
            ident.thumb_ref = thumb_ref

    def best_match(self, app: np.ndarray) -> Optional[tuple[str, float]]:
        """Appearance-only lookup used for tentative live labels. Never updates profiles."""
        best = None
        for ident in self.ids.values():
            if not ident.outfits:
                continue
            s = max(float(app @ o.vec) for o in ident.outfits)
            if best is None or s > best[1]:
                best = (ident.gid, s)
        return best

    def components(self, batch: list[tuple[TrackletData, Optional[np.ndarray]]]) -> list[list[int]]:
        """Indices of the batch grouped into components that must be assigned jointly, in time order.

        Tracklets that overlap in time are mutually exclusive (two people), so they are assigned
        together. Tracklets on cameras with overlapping views may be one person seen twice, so they
        are not linked; the later one is matched after the earlier one has entered the gallery.
        """
        order = sorted(range(len(batch)), key=lambda i: batch[i][0].record.start_ts)
        comps: list[list[int]] = []
        for i in order:
            r = batch[i][0].record
            linked = [
                c
                for c in comps
                if any(
                    _overlap(r.start_ts, r.end_ts, batch[j][0].record.start_ts, batch[j][0].record.end_ts)
                    and not self.coexist(r.camera_id, batch[j][0].record.camera_id)
                    for j in c
                )
            ]
            merged = [i]
            for c in linked:
                merged += c
                comps.remove(c)
            comps.append(sorted(merged, key=lambda k: batch[k][0].record.start_ts))
        comps.sort(key=lambda c: batch[c[0]][0].record.start_ts)
        return comps

    def assign(self, batch: list[tuple[TrackletData, Optional[np.ndarray]]]) -> list[IdentityVerdict]:
        """Jointly assign a batch of closed tracklets without changing the gallery. Returns one verdict per tracklet."""
        verdicts: dict[str, IdentityVerdict] = {}
        for comp in self.components(batch):
            self._assign_component([batch[i] for i in comp], verdicts)
        return [verdicts[b[0].record.tracklet_id] for b in batch]

    def _assign_component(self, items: list[tuple[TrackletData, Optional[np.ndarray]]], verdicts: dict[str, IdentityVerdict]) -> None:
        ids = list(self.ids.values())
        n, m = len(items), len(ids)
        S = np.full((n, m + n), INFEASIBLE, dtype=np.float64)
        scored: dict[tuple[int, int], Scored] = {}
        for i, (t, app) in enumerate(items):
            r = t.record
            for j, ident in enumerate(ids):
                if not self.feasible(ident, r.camera_id, r.start_ts, r.end_ts):
                    continue
                # With the veto set, a clearly different face rules the candidate out, as a time
                # overlap does; the face still adds nothing to the score of the others.
                if self.face_veto and self.faces_differ(getattr(t, "face", None), ident.face):
                    continue
                sc = self.score(t, app, ident)
                bonus = self.seat_bonus(t, ident, sc.score)
                if bonus > 0:
                    sc.channels.route = f"{sc.channels.route}+seat"
                hop = self.transit_bonus(t, ident, sc.score)
                if hop > 0:
                    sc.channels.route = f"{sc.channels.route}+transit"
                    bonus += hop
                scored[(i, j)] = sc
                S[i, j] = sc.score + bonus
            S[i, m + i] = self.tau_reject
        rows, cols = linear_sum_assignment(-S)
        for i, j in zip(rows, cols):
            t, app = items[i]
            r = t.record
            feas = sorted(((S[i, k], ids[k].gid) for k in range(m) if S[i, k] > INFEASIBLE / 4), reverse=True)
            b1 = feas[0][0] if feas else None
            b2 = feas[1][0] if len(feas) > 1 else None
            cands = [(gid, round(float(s), 4)) for s, gid in feas[:5]]
            _day(r.start_ts)
            if j < m and S[i, j] > INFEASIBLE / 4:
                ident = ids[j]
                sc = scored[(i, j)]
                others = [S[i, k] for k in range(m) if k != j and S[i, k] > INFEASIBLE / 4]
                runner_up = max(others) if others else None
                margin = float(S[i, j] - runner_up) if runner_up is not None else 1.0
                # A near-tie only matters when the runner-up is itself a plausible match.
                contested = runner_up is not None and runner_up >= self.tau_accept and margin < self.margin
                thin = self.cfg.min_known_frames > 0 and r.n_frames < self.cfg.min_known_frames
                reliability = _reliability(t, app)
                unreliable = self.cfg.min_known_reliability > 0 and reliability < self.cfg.min_known_reliability
                if S[i, j] >= self.tau_accept and not contested and not thin and not unreliable:
                    kind = IdentityVerdictKind.known
                    reason = f"{sc.channels.route} match"
                elif unreliable and S[i, j] >= self.tau_accept and not contested:
                    kind = IdentityVerdictKind.ambiguous
                    reason = f"too little reliable evidence ({reliability} reliability, {self.cfg.min_known_reliability} needed)"
                elif S[i, j] >= self.tau_accept and not contested:
                    kind = IdentityVerdictKind.ambiguous
                    reason = f"too little evidence ({r.n_frames} frames, {self.cfg.min_known_frames} needed)"
                else:
                    kind = IdentityVerdictKind.ambiguous
                    reason = "score between thresholds" if S[i, j] < self.tau_accept else "two candidates too close"
                verdicts[r.tracklet_id] = IdentityVerdict(
                    tracklet_id=r.tracklet_id,
                    verdict=kind,
                    global_id=ident.gid if kind == IdentityVerdictKind.known else None,
                    score=float(S[i, j]),
                    margin=float(margin),
                    channels=sc.channels,
                    candidates=cands,
                    reason=reason,
                    reliability=_reliability(t, app),
                )
            else:
                ch = ChannelScores()
                if b1 is not None:
                    best_gid = feas[0][1]
                    ch = scored[(i, [k for k in range(m) if ids[k].gid == best_gid][0])].channels
                # When no channel was reliable against any candidate, abstain instead of enrolling
                # a new identity, otherwise unreliable tracklets would fill the gallery with duplicates.
                tried = [scored[(i, k)] for k in range(m) if (i, k) in scored]
                abstained = bool(tried) and all(sc.channels.route == "abstain" for sc in tried)
                if abstained:
                    ch = ChannelScores(route="abstain")
                # A short glimpse that matches nobody is not enough to enrol a new person where the
                # site says so: it stays ambiguous, and consolidation may still give it an id later.
                too_short = (not abstained and self.enrol_min_s > 0 and r.end_ts - r.start_ts < self.enrol_min_s
                             and (not self.enrol_min_cameras or r.camera_id in self.enrol_min_cameras))
                verdicts[r.tracklet_id] = IdentityVerdict(
                    tracklet_id=r.tracklet_id,
                    verdict=IdentityVerdictKind.ambiguous if (abstained or too_short) else IdentityVerdictKind.unknown,
                    global_id=None,
                    score=float(b1) if b1 is not None else 0.0,
                    margin=float(b1 - b2) if (b1 is not None and b2 is not None) else 0.0,
                    channels=ch,
                    candidates=cands,
                    reason="no reliable channel" if abstained else (f"too short to enrol a new id (under {self.enrol_min_s:g} s)" if too_short else
                                                                    ("no identity above the reject threshold" if feas else "gallery empty or all candidates seen elsewhere at the same time")),
                    reliability=0.0 if abstained else _reliability(t, app),
                )
        self._companion_pass(items, ids, S, verdicts)

    def _trace(self, t: TrackletData, gid: str, reliable: bool = True):
        r = t.record
        return make_trace(r.tracklet_id, gid, r.camera_id, r.start_ts, r.end_ts, t.boxes, t.timestamps, reliable)

    def note_decision(self, t: TrackletData, v: IdentityVerdict) -> list[tuple[str, str]]:
        """Feed a decided tracklet to the companion graph; returns edges that just started to count."""
        if not self.cfg.companion_prior or not v.global_id:
            return []
        trace = self._trace(t, v.global_id, reliable=not v.companion_supported)
        return self.companions.record(trace, _day(t.record.start_ts)) if trace is not None else []

    def _companion_pass(self, items, ids: list[Identity], S: np.ndarray, verdicts: dict[str, IdentityVerdict]) -> None:
        """Lift ambiguous tracklets that walk with a reliably identified anchor (see companion.py).

        The bonus goes only to identities that are companions of the anchor, is capped at
        ``companion_bonus_steps`` calibrated steps (one step is the ambiguity margin), applies only
        when the raw score is already a plausible match, and never to an identity another tracklet in
        the component took. It cannot enrol anyone: a tracklet that matches nobody stays unknown.
        """
        if not self.cfg.companion_prior or not ids:
            return
        step = self.cfg.companion_bonus_steps * self.margin
        known = {tid: v for tid, v in verdicts.items() if v.verdict == IdentityVerdictKind.known and v.global_id}
        taken = {v.global_id for v in known.values()}
        traces = {}
        for t, _ in items:
            tr = self._trace(t, "", reliable=False)
            if tr is not None:
                traces[t.record.tracklet_id] = tr
        for i, (t, _) in enumerate(items):
            r = t.record
            v = verdicts[r.tracklet_id]
            tr = traces.get(r.tracklet_id)
            if v.verdict != IdentityVerdictKind.ambiguous or v.channels.route == "abstain" or tr is None:
                continue
            anchors: dict[str, tuple[str, float]] = {}
            for t2, _ in items:
                v2 = known.get(t2.record.tracklet_id)
                tr2 = traces.get(t2.record.tracklet_id)
                if v2 is None or tr2 is None or t2.record.tracklet_id == r.tracklet_id or v2.companion_supported:
                    continue
                secs = shared_walking_seconds(tr, tr2, self.cfg)
                if secs > 0 and v2.global_id not in anchors:
                    anchors[v2.global_id] = (t2.record.tracklet_id, secs)
            for other, secs in self.companions.anchors_for(tr):
                if other.gid in self.ids and other.gid not in anchors:
                    anchors[other.gid] = (other.tracklet_id, secs)
            if not anchors:
                continue
            boosted: dict[int, tuple[float, dict]] = {}
            for j, ident in enumerate(ids):
                if S[i, j] <= INFEASIBLE / 4:
                    continue
                best: Optional[tuple[float, dict]] = None
                if ident.gid not in taken and ident.gid not in anchors and S[i, j] >= self.tau_reject:
                    for agid, (atid, secs) in anchors.items():
                        st = self.companions.strength(agid, ident.gid, r.start_ts)
                        if st["counts"] and (best is None or st["weight"] > best[1]["edge_weight"]):
                            best = (step * st["weight"], {"anchor_global_id": agid, "anchor_tracklet": atid, "shared_seconds_now": round(secs, 1), "edge_days": st["days"], "edge_seconds": st["seconds"], "edge_weight": st["weight"]})
                boosted[j] = (float(S[i, j]) + (best[0] if best else 0.0), best[1] if best else {})
            winners = [(sc, j, info) for j, (sc, info) in boosted.items() if info and sc >= self.tau_accept]
            if not winners:
                continue
            sc, j, info = max(winners, key=lambda w: w[0])
            others = [b[0] for k, b in boosted.items() if k != j]
            runner_up = max(others) if others else None
            if runner_up is not None and runner_up >= self.tau_accept and sc - runner_up < self.margin:
                continue
            raw = float(S[i, j])
            verdicts[r.tracklet_id] = v.model_copy(
                update={
                    "verdict": IdentityVerdictKind.known,
                    "global_id": ids[j].gid,
                    "score": sc,
                    "margin": float(sc - runner_up) if runner_up is not None else 1.0,
                    "reason": "companion supported match",
                    "companion_supported": True,
                    "reliability": round(v.reliability * self.cfg.companion_reliability_factor, 4),
                    "companion": {**info, "raw_score": round(raw, 4), "bonus": round(sc - raw, 4)},
                }
            )
            taken.add(ids[j].gid)

    def merge_provisional(self) -> list[tuple[str, str, float]]:
        """Merge identities that are clearly the same person and were never seen at the same time.

        Returns (kept, absorbed, similarity) for each merge. Only pairs where at least one side is
        still provisional are considered, so established identities are never silently fused.
        """
        merges = []
        changed = True
        while changed:
            changed = False
            for a, b in itertools.combinations(sorted(self.ids.values(), key=lambda x: x.created_ts), 2):
                if not (a.provisional or b.provisional):
                    continue
                if any(not self.feasible(b, cam, s, e) for s, e, cam in a.intervals):
                    continue
                if not a.outfits or not b.outfits:
                    continue
                s_app = max(float(x.vec @ y.vec) for x in a.outfits for y in b.outfits)
                s_gait = self.gait.similarity(a.gait, b.gait) if (a.gait is not None and b.gait is not None) else None
                sim = s_app if s_gait is None else 0.5 * s_app + 0.5 * s_gait
                # Two people in near identical clothes (a classroom in uniform colours) look the
                # same to appearance; when the face channel or the face veto is on and both have
                # a face, different faces keep them apart.
                if self.face_blocks(a.face, b.face):
                    continue
                if sim >= self.cfg.provisional_merge_sim and (s_gait is None or s_gait >= 0.6):
                    self._merge(a, b)
                    merges.append((a.gid, b.gid, round(sim, 4)))
                    changed = True
                    break
        return merges

    def _merge(self, keep: Identity, gone: Identity) -> None:
        for o in gone.outfits:
            keep.outfits.append(o)
        keep.outfits.sort(key=lambda o: o.last_ts)
        keep.outfits = keep.outfits[-self.cfg.max_outfits:]
        if gone.gait is not None:
            keep.gait = gone.gait if keep.gait is None else (keep.gait * keep.gait_count + gone.gait * gone.gait_count) / (keep.gait_count + gone.gait_count)
            keep.gait_count += gone.gait_count
        if gone.face is not None:
            keep.face = gone.face if keep.face is None else l2n(keep.face * keep.face_count + gone.face * gone.face_count)
            keep.face_count += gone.face_count
        keep.intervals += gone.intervals
        for cam, seat in gone.seats.items():
            if cam not in keep.seats or seat[0] > keep.seats[cam][0]:
                keep.seats[cam] = seat
        keep.sightings += gone.sightings
        self.companions.remap(gone.gid, keep.gid)
        keep.cameras |= gone.cameras
        keep.days |= gone.days
        keep.provisional = keep.sightings < 2
        keep.merged_from.append(gone.gid)
        del self.ids[gone.gid]


# The cosine similarity of two SFace vectors at and above which OpenCV's model card calls them the
# same person (0.363 on LFW). Below it, two identities are not merged on appearance alone.
FACE_SAME_MIN = 0.363


def _reliability(t: TrackletData, app: Optional[np.ndarray]) -> float:
    """The better of the two channels' reliability for this tracklet, between 0 and 1."""
    a = float(t.appearance_reliability) if app is not None else 0.0
    g = float(t.gait_reliability) if t.gait is not None else 0.0
    return round(max(0.0, min(1.0, max(a, g))), 4)


def _seat_box(boxes, first: bool, n: int = 5) -> list[float]:
    """The median box of a tracklet's first (or last) ``n`` frames: where the person sat then."""
    part = boxes[:n] if first else boxes[-n:]
    return [float(v) for v in np.median(np.asarray(part, dtype=np.float64), axis=0)]


def _box_iou(a: list[float], b: list[float]) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def _overlap(a0: float, a1: float, b0: float, b1: float, tol: float = 0.2) -> bool:
    return a0 < b1 - tol and b0 < a1 - tol


def _day(ts: float) -> str:

    return local(ts).strftime("%Y-%m-%d")
