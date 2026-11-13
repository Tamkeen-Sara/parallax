"""Per-camera tracking.

People are tracked with ByteTrack (through the ``supervision`` package, MIT licence). Carried
objects are tracked with a small IoU tracker that tolerates long stillness, since a left bag does
not move. Each camera has its own tracker instance; identities across cameras are Module 2's job.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import Optional

import numpy as np

from parallax.perception.detectors import Detections


def iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)), np.float32)
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / (area_a[:, None] + area_b[None, :] - inter + 1e-6)


@dataclass
class _Track:
    tid: int
    box: np.ndarray
    last_seen: float
    hits: int


class IoUTracker:
    """Greedy IoU association with a time-based expiry."""

    def __init__(self, iou_threshold: float = 0.3, max_age_s: float = 2.0, min_hits: int = 2):
        self.iou_threshold = iou_threshold
        self.max_age_s = max_age_s
        self.min_hits = min_hits
        self.tracks: list[_Track] = []
        self.next_id = 1

    def update(self, xyxy: np.ndarray, ts: float) -> np.ndarray:
        """Return a track id per detection (0 means not yet confirmed)."""
        self.tracks = [t for t in self.tracks if ts - t.last_seen <= self.max_age_s]
        ids = np.zeros(len(xyxy), dtype=int)
        if len(self.tracks) and len(xyxy):
            m = iou_matrix(xyxy, np.stack([t.box for t in self.tracks]))
            used_d, used_t = set(), set()
            for flat in np.argsort(-m, axis=None):
                d, t = np.unravel_index(flat, m.shape)
                if m[d, t] < self.iou_threshold:
                    break
                if d in used_d or t in used_t:
                    continue
                used_d.add(d)
                used_t.add(t)
                tr = self.tracks[t]
                tr.box, tr.last_seen, tr.hits = xyxy[d], ts, tr.hits + 1
                ids[d] = tr.tid if tr.hits >= self.min_hits else 0
        for d in range(len(xyxy)):
            if ids[d] == 0 and not any(np.array_equal(t.box, xyxy[d]) for t in self.tracks):
                tr = _Track(self.next_id, xyxy[d], ts, 1)
                self.next_id += 1
                self.tracks.append(tr)
                ids[d] = tr.tid if self.min_hits <= 1 else 0
        return ids


class PersonTracker:
    """ByteTrack from ``supervision`` when it is available, otherwise the IoU tracker.

    ``supervision`` 0.31 removed ``sv.ByteTrack`` (it moved to Roboflow's separate ``trackers``
    package), so the dependency is pinned below 0.31. If ByteTrack is asked for and cannot be
    built, the fallback is announced with a warning and its reason is kept in
    ``fallback_reason``: identity quality drops sharply with the IoU tracker, and a silent switch
    once made the demo's wrong identity rate jump from about 0.001 to 0.22.
    """

    def __init__(self, backend: str = "bytetrack", frame_rate: float = 5.0, lost_seconds: float = 1.5, match_threshold: float = 0.8):
        self.backend = backend
        self.impl = None
        self.fallback_reason: Optional[str] = None
        if backend == "bytetrack":
            try:
                import supervision as sv
            except ImportError:
                sv = None
                self.fallback_reason = "the supervision package is not installed"
            if sv is not None and not hasattr(sv, "ByteTrack"):
                self.fallback_reason = (f"supervision {getattr(sv, '__version__', '?')} has no ByteTrack; "
                                        "install supervision<0.31 as pinned in pyproject.toml")
            elif sv is not None:
                self.sv = sv
                self.impl = sv.ByteTrack(
                    track_activation_threshold=0.3,
                    lost_track_buffer=max(2, int(lost_seconds * frame_rate)),
                    minimum_matching_threshold=match_threshold,
                    frame_rate=max(1, int(round(frame_rate))),
                    minimum_consecutive_frames=2,
                )
            if self.impl is None:
                warnings.warn(f"ByteTrack is unavailable ({self.fallback_reason}); falling back to the IoU tracker, "
                              "which switches identities far more often", RuntimeWarning, stacklevel=2)
        if self.impl is None:
            self.backend = "iou"
            self.iou = IoUTracker(0.25, lost_seconds, 2)

    def update(self, det: Detections, ts: float) -> np.ndarray:
        """Return a local track id for each detection, 0 when the track is not yet confirmed."""
        if len(det) == 0:
            if self.impl is not None:
                self.impl.update_with_detections(self.sv.Detections.empty())
            return np.zeros(0, dtype=int)
        if self.impl is None:
            return self.iou.update(det.xyxy, ts)
        svd = self.sv.Detections(
            xyxy=det.xyxy.astype(np.float32),
            confidence=det.scores.astype(np.float32),
            class_id=np.zeros(len(det), dtype=int),
            data={"idx": np.arange(len(det))},
        )
        out = self.impl.update_with_detections(svd)
        ids = np.zeros(len(det), dtype=int)
        for idx, tid in zip(out.data.get("idx", []), out.tracker_id if out.tracker_id is not None else []):
            ids[int(idx)] = int(tid)
        return ids


class CameraTrackers:
    def __init__(self, backend: str, frame_rate: float, lost_seconds: float, match_threshold: float = 0.8):
        self.backend = backend
        self.frame_rate = frame_rate
        self.lost_seconds = lost_seconds
        self.match_threshold = match_threshold
        self.person: dict[str, PersonTracker] = {}
        self.objects: dict[str, IoUTracker] = {}

    def update(self, camera_id: str, persons: Detections, objects: Detections, ts: float) -> tuple[np.ndarray, np.ndarray]:
        if camera_id not in self.person:
            self.person[camera_id] = PersonTracker(self.backend, self.frame_rate, self.lost_seconds, self.match_threshold)
            self.objects[camera_id] = IoUTracker(0.2, max_age_s=6.0, min_hits=3)
        return self.person[camera_id].update(persons, ts), self.objects[camera_id].update(objects.xyxy, ts)


def nearest_gt(box: np.ndarray, gt: Optional[list]) -> Optional[dict]:
    """Return the ground-truth person entry that best overlaps a box, if any overlaps enough."""
    if not gt:
        return None
    boxes = np.array([g["bbox"] for g in gt], np.float32)
    m = iou_matrix(box[None, :], boxes)[0]
    j = int(np.argmax(m))
    return gt[j] if m[j] >= 0.3 else None
