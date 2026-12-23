"""Tracklet preparation: purity check, adaptive crop selection and gait segments.

A tracklet is one person's continuous stay in one camera. ByteTrack occasionally swaps the ids
of two people who cross, so a raw track can contain two people. The purity check watches the
appearance of each clean (unoccluded) observation against the running mean of the current
segment and cuts the track where it jumps for two observations in a row. Each pure segment
becomes its own tracklet.

Adaptive sampling keeps a crop only when it adds something: its similarity to every crop already
kept must be below ``adaptive_tau``. A person standing still contributes one or two crops; a
person who turns around contributes several.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from parallax.core.config import ReIDConfig
from parallax.core.schemas import Observation, Tracklet
from parallax.modules.base import TrackletData
from parallax.modules.reid.embedders import l2n
from parallax.modules.reid.gait import GaitEncoder, walking_mask


def occlusion_ratios(obs: list[Observation]) -> list[float]:
    """Fraction of each box covered by another person's box in the same frame."""
    boxes = np.array([o.bbox.as_list() for o in obs], np.float32)
    out = []
    for i, b in enumerate(boxes):
        area = max(1.0, (b[2] - b[0]) * (b[3] - b[1]))
        worst = 0.0
        for j, o in enumerate(boxes):
            if i == j:
                continue
            ix = max(0.0, min(b[2], o[2]) - max(b[0], o[0]))
            iy = max(0.0, min(b[3], o[3]) - max(b[1], o[1]))
            worst = max(worst, ix * iy / area)
        out.append(worst)
    return out


@dataclass
class _Segment:
    camera_id: str
    local_track_id: int
    seg_no: int
    start_frame: int
    start_ts: float
    last_ts: float = 0.0
    n: int = 0
    scores: list[float] = field(default_factory=list)
    occl: list[float] = field(default_factory=list)
    boxes: list[list[float]] = field(default_factory=list)
    ts: list[float] = field(default_factory=list)
    kps: list[Optional[np.ndarray]] = field(default_factory=list)
    gts: Counter = field(default_factory=Counter)
    kept_emb: list[np.ndarray] = field(default_factory=list)
    kept_q: list[float] = field(default_factory=list)
    kept_crops: list[np.ndarray] = field(default_factory=list)
    clean_emb_sum: Optional[np.ndarray] = None
    clean_n: int = 0
    jump_streak: int = 0
    best_q: float = -1.0
    best_crop: Optional[np.ndarray] = None
    tentative: Optional[dict] = None
    last_label_ts: float = 0.0
    prev_tracklet: Optional[str] = None  # the chunk this one continues, when a long stay was cut
    # Added to the id only when camera, track and start frame repeat an id already given out, as
    # on a corridor camera recorded as many short clips whose frame numbers restart at zero.
    id_suffix: str = ""
    # The last gait vector a live label computed and how many keypoint frames it used (see finalize).
    live_gait: Optional[np.ndarray] = None
    live_gait_n: int = 0
    # Usable faces seen on this segment: their summed unit vectors and detector scores.
    face_sum: Optional[np.ndarray] = None
    face_scores: list[float] = field(default_factory=list)

    @property
    def tracklet_id(self) -> str:
        return f"{self.camera_id}:{self.local_track_id}:{self.start_frame}{self.id_suffix}"

    def mean_emb(self) -> Optional[np.ndarray]:
        if self.clean_emb_sum is None or self.clean_n == 0:
            return None
        return l2n(self.clean_emb_sum / self.clean_n)


def _has_neighbour(obs: list[Observation], i: int, reach: float = 1.5) -> bool:
    """Whether another person in the frame is within ``reach`` box widths of person ``i``."""
    b = obs[i].bbox
    cx, cy, w = (b.x1 + b.x2) / 2, (b.y1 + b.y2) / 2, max(b.x2 - b.x1, 1.0)
    for j, o in enumerate(obs):
        if j == i:
            continue
        ob = o.bbox
        if abs((ob.x1 + ob.x2) / 2 - cx) < reach * w + (ob.x2 - ob.x1) / 2 and abs((ob.y1 + ob.y2) / 2 - cy) < (b.y2 - b.y1 + ob.y2 - ob.y1) / 2:
            return True
    return False


def crop_quality(boxes: list[list[float]], full_height: float = 200.0, full_aspect: float = 2.0) -> float:
    """How much of a person the crops show, from 0 (tiny or squat) to 1 (large, upright, full body).

    Re-ID embeddings of small crops and of squat crops (a person seated or cut off by a desk) match
    the same person poorly: on the CHIRLA office cameras, tracklets under 120 pixels tall had a
    mean same-person similarity of 0.43 against 0.72 above 300 pixels. The median over the
    tracklet's frames keeps a few good frames from hiding a mostly poor stay.
    """
    if not boxes:
        return 0.0
    b = np.asarray(boxes, np.float32)
    h = np.maximum(b[:, 3] - b[:, 1], 1.0)
    w = np.maximum(b[:, 2] - b[:, 0], 1.0)
    q = np.minimum(1.0, h / full_height) * np.minimum(1.0, (h / w) / full_aspect)
    return float(np.median(q))


class TrackletBuilder:
    def __init__(self, cfg: ReIDConfig, gait: GaitEncoder, fps: float, min_clean: int = 3):
        self.cfg = cfg
        self.gait = gait
        self.fps = fps
        self.min_clean = min_clean
        self.active: dict[tuple[str, int], _Segment] = {}
        self.seg_counter: Counter = Counter()
        self.issued: set[str] = set()

    def _new_segment(self, o: Observation, prev_tracklet: Optional[str] = None) -> _Segment:
        key = (o.camera_id, o.local_track_id)
        self.seg_counter[key] += 1
        seg = _Segment(o.camera_id, o.local_track_id, self.seg_counter[key], o.frame_idx, o.ts, o.ts, prev_tracklet=prev_tracklet)
        # Tracklet ids must be unique: a repeated id made a chunk its own parent, and the walk up
        # the chunk chain in Module 2 then never ended, which froze the replay.
        n = 1
        while seg.tracklet_id in self.issued:
            n += 1
            seg.id_suffix = f"r{n}"
        self.issued.add(seg.tracklet_id)
        return seg

    def update(self, obs: list[Observation], crops: list[np.ndarray], embs, faces=None) -> list[_Segment]:
        """Add one frame's observations. Returns segments that the purity check just closed.

        ``embs[i]`` may be None for a person whose appearance was not embedded on this frame; the
        box and keypoints are still recorded, and the appearance steps skip that frame. ``faces[i]``
        is a (unit vector, detector score) pair when the face channel saw person ``i`` on this
        frame, and None otherwise.
        """
        closed: list[_Segment] = []
        occ = occlusion_ratios(obs) if obs else []
        for i, o in enumerate(obs):
            key = (o.camera_id, o.local_track_id)
            seg = self.active.get(key)
            if seg is None:
                seg = self._new_segment(o)
                self.active[key] = seg
            elif self.cfg.max_tracklet_seconds > 0 and o.ts - seg.start_ts >= self.cfg.max_tracklet_seconds and seg.clean_n >= self.min_clean:
                # A long stay is cut into chunks so that a seated person still receives an id. The
                # next chunk remembers this one, so the live label can carry the decided id forward.
                closed.append(seg)
                seg = self._new_segment(o, prev_tracklet=seg.tracklet_id)
                self.active[key] = seg
            e = embs[i]
            clean = occ[i] < self.cfg.clean_max_occlusion
            # A track swap needs another person close by to swap with. A lone person who falls, sits
            # or bends changes appearance abruptly too, and cutting that track lost their id.
            if e is not None and clean and seg.clean_n >= 3 and _has_neighbour(obs, i):
                m = seg.mean_emb()
                if m is not None and 1.0 - float(m @ e) > self.cfg.purity_split_threshold:
                    seg.jump_streak += 1
                else:
                    seg.jump_streak = 0
                if seg.jump_streak >= 2:
                    # The track now shows a different person: close the pure part, start a new segment.
                    closed.append(seg)
                    seg = self._new_segment(o)
                    self.active[key] = seg
            seg.n += 1
            seg.last_ts = o.ts
            seg.scores.append(o.score)
            seg.occl.append(occ[i])
            seg.boxes.append(o.bbox.as_list())
            seg.ts.append(o.ts)
            seg.kps.append(np.array(o.keypoints, np.float32) if o.keypoints is not None else None)
            if o.gt_identity:
                seg.gts[o.gt_identity] += 1
            f = faces[i] if faces is not None else None
            # A face is used only when it is clearly a face and the person is not overlapped, since
            # the face of a neighbour can sit inside an overlapped box.
            if f is not None and clean and f[1] >= self.cfg.face_min_score:
                seg.face_sum = f[0].astype(np.float32) if seg.face_sum is None else seg.face_sum + f[0]
                seg.face_scores.append(float(f[1]))
            if clean and e is not None:
                seg.clean_emb_sum = e.copy() if seg.clean_emb_sum is None else seg.clean_emb_sum + e
                seg.clean_n += 1
                h = o.bbox.h
                q = o.score * min(1.0, h / 160.0) * (1.0 - occ[i])
                if not seg.kept_emb or (
                    len(seg.kept_emb) < self.cfg.max_crops and max(float(k @ e) for k in seg.kept_emb) < self.cfg.adaptive_tau
                ):
                    seg.kept_emb.append(e)
                    seg.kept_q.append(q)
                    seg.kept_crops.append(crops[i])
                if q > seg.best_q:
                    seg.best_q, seg.best_crop = q, crops[i]
        return closed

    def expire(self, now: float, lost_seconds: float, camera_id: Optional[str] = None) -> list[_Segment]:
        out = []
        for key, seg in list(self.active.items()):
            if camera_id is not None and key[0] != camera_id:
                continue
            if now - seg.last_ts > lost_seconds:
                out.append(self.active.pop(key))
        return out

    def flush(self) -> list[_Segment]:
        out = list(self.active.values())
        self.active.clear()
        return out

    def finalize(self, seg: _Segment, live: bool = False) -> Optional[TrackletData]:
        """Turn a segment into a tracklet with aggregated appearance and gait. None if too short.

        ``live`` is the provisional label of a person still in view, refreshed every second. The
        gait model then runs again only once the keypoint sequence has grown by half since its last
        run, and the vector from that run is reused in between. Without this the gait model ran
        over the whole growing sequence every second for every open track, which made a CPU replay
        of site A take days. The final decision (``live`` false) always encodes the full sequence.
        """
        if seg.clean_n < self.min_clean or not seg.kept_emb:
            return None
        q = np.array(seg.kept_q, np.float32) + 1e-3
        app = l2n((np.stack(seg.kept_emb) * q[:, None]).sum(0))
        visibility = float(1.0 - np.mean(seg.occl))
        app_rel = float(min(1.0, visibility * min(1.0, len(seg.kept_emb) / max(1, self.cfg.min_crops)) * np.mean(seg.scores) / 0.8))
        gait_vec = None
        gait_rel = 0.0
        walking = 0
        valid = [k for k in seg.kps if k is not None]
        if len(valid) >= 6:
            seq = np.stack(valid)
            walking = int(walking_mask(seq).sum())
            conf = float(np.mean(seq[:, :, 2]))
            if walking >= self.cfg.gait_min_walking_frames and conf >= self.cfg.gait_min_keypoint_conf:
                if live and seg.live_gait is not None and len(valid) < 1.5 * seg.live_gait_n:
                    gait_vec = seg.live_gait
                else:
                    gait_vec = self.gait.encode(valid, self.fps)
                    if live:
                        seg.live_gait, seg.live_gait_n = gait_vec, len(valid)
                if gait_vec is not None:
                    gait_rel = float(min(1.0, walking / (2.0 * self.cfg.gait_min_walking_frames)) * min(1.0, conf / 0.7))
        quality = crop_quality(seg.boxes)
        gt = seg.gts.most_common(1)[0][0] if seg.gts else None
        rec = Tracklet(
            tracklet_id=seg.tracklet_id,
            camera_id=seg.camera_id,
            local_track_id=seg.local_track_id,
            start_ts=seg.start_ts,
            end_ts=seg.last_ts,
            n_frames=seg.n,
            n_kept_crops=len(seg.kept_emb),
            mean_score=float(np.mean(seg.scores)),
            visibility=visibility,
            walking_frames=walking,
            gt_identity=gt,
            attributes={"crop_quality": round(quality, 3), "faces_seen": len(seg.face_scores), **({"gt_purity": round(seg.gts.most_common(1)[0][1] / max(1, sum(seg.gts.values())), 3)} if seg.gts else {})},
        )
        face_vec, face_rel = None, 0.0
        if seg.face_sum is not None and len(seg.face_scores) >= self.cfg.face_min_count:
            face_vec = l2n(seg.face_sum)
            # Trust grows with the number of faces seen, up to twice the minimum, and with how sure
            # the face detector was about them.
            face_rel = float(min(1.0, len(seg.face_scores) / (2.0 * self.cfg.face_min_count)) * min(1.0, np.mean(seg.face_scores)))
        crops = list(seg.kept_crops)
        if seg.best_crop is not None:
            crops = [seg.best_crop] + [c for c in crops if c is not seg.best_crop]
        return TrackletData(
            record=rec,
            crops=crops,
            appearance=app,
            gait=gait_vec,
            gait_reliability=gait_rel,
            appearance_reliability=app_rel,
            keypoints=seg.kps,
            boxes=seg.boxes,
            timestamps=seg.ts,
            face=face_vec,
            face_reliability=face_rel,
        )
