"""Shared perception: run once per sampled frame, read by every module."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Optional

import numpy as np

from parallax.core.config import PerceptionConfig
from parallax.core.schemas import BBox, ObjectObservation, Observation
from parallax.perception.detectors import CARRIED, Detections, build_detector
from parallax.perception.pose import build_pose
from parallax.perception.tracking import CameraTrackers, nearest_gt
from parallax.perception.video import Frame


@dataclass
class PerceptionResult:
    frame: Frame
    persons: list[Observation]
    objects: list[ObjectObservation]
    latency_ms: dict[str, float] = field(default_factory=dict)
    # Extra per-person channels of this frame (``parallax.perception.channels``), by channel name:
    # {"rows": indices into ``persons``, "vecs": one vector per row, "scores": optional}.
    channels: dict[str, Any] = field(default_factory=dict)


class Perception:
    def __init__(self, cfg: PerceptionConfig):
        self.cfg = cfg
        self.detector = build_detector(cfg.detector, cfg.min_person_height, cfg.detector_threshold, cfg.rfdetr_size, cfg.fallback_detector)
        if cfg.slice_grid:
            from parallax.perception.detectors import SlicedDetector

            cols, rows = (int(x) for x in cfg.slice_grid.lower().split("x"))
            self.detector = SlicedDetector(self.detector, rows=rows, cols=cols, overlap=cfg.slice_overlap)
        self.pose = build_pose(cfg.pose, cfg.device, cfg.pose_model)
        self.trackers = CameraTrackers(cfg.tracker, cfg.sample_fps, cfg.track_lost_seconds, cfg.track_match_threshold)

    def __call__(self, frame: Frame) -> PerceptionResult:
        lat: dict[str, float] = {}
        t0 = time.perf_counter()
        det = self.detector.detect(frame)
        lat["detect"] = (time.perf_counter() - t0) * 1000
        is_person = np.array([lbl == "person" for lbl in det.labels], dtype=bool)
        is_obj = np.array([lbl in CARRIED or lbl == "object" for lbl in det.labels], dtype=bool)
        persons = det.select(is_person) if len(det) else Detections.empty()
        objects = det.select(is_obj) if len(det) else Detections.empty()
        if len(persons):
            h = persons.xyxy[:, 3] - persons.xyxy[:, 1]
            persons = persons.select(h >= self.cfg.min_person_height)
        t1 = time.perf_counter()
        pid, oid = self.trackers.update(frame.camera_id, persons, objects, frame.ts)
        lat["track"] = (time.perf_counter() - t1) * 1000
        t2 = time.perf_counter()
        kps = self.pose.estimate(frame, persons) if len(persons) else []
        lat["pose"] = (time.perf_counter() - t2) * 1000
        gt_persons = frame.sidecar.get("persons") if frame.sidecar else None
        obs: list[Observation] = []
        for i in range(len(persons)):
            if pid[i] <= 0:
                continue
            gt_id = persons.gt_ids[i] if persons.gt_ids is not None else None
            if gt_id is None and gt_persons:
                g = nearest_gt(persons.xyxy[i], gt_persons)
                gt_id = g["id"] if g else None
            k: Optional[np.ndarray] = kps[i] if i < len(kps) else None
            obs.append(
                Observation(
                    camera_id=frame.camera_id,
                    frame_idx=frame.frame_idx,
                    ts=frame.ts,
                    local_track_id=int(pid[i]),
                    bbox=BBox(x1=float(persons.xyxy[i, 0]), y1=float(persons.xyxy[i, 1]), x2=float(persons.xyxy[i, 2]), y2=float(persons.xyxy[i, 3])),
                    score=float(persons.scores[i]),
                    keypoints=k.tolist() if k is not None else None,
                    gt_identity=gt_id,
                )
            )
        objs: list[ObjectObservation] = []
        for i in range(len(objects)):
            if oid[i] <= 0:
                continue
            b = objects.xyxy[i]
            objs.append(
                ObjectObservation(
                    camera_id=frame.camera_id,
                    frame_idx=frame.frame_idx,
                    ts=frame.ts,
                    local_track_id=int(oid[i]),
                    bbox=BBox(x1=float(b[0]), y1=float(b[1]), x2=float(b[2]), y2=float(b[3])),
                    label=objects.labels[i],
                    score=float(objects.scores[i]),
                )
            )
        return PerceptionResult(frame, obs, objs, lat)
