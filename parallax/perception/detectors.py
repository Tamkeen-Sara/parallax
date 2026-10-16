"""Detection backends behind one interface.

- ``RFDETRDetector`` is the production detector named in the proposal (Apache-2.0). It needs the
  ``rfdetr`` package and its weights on the GPU workstation.
- ``MotionDetector`` uses background subtraction. It needs no weights, so the platform runs on a
  laptop with a static camera, and it also finds static left-behind objects through a dual
  background model (a long-memory and a short-memory background).
- ``SidecarDetector`` reads ground-truth boxes shipped next to a video (synthetic demo footage,
  or annotated benchmark videos). It lets Re-ID be evaluated independently of detection errors,
  which is the standard "ground-truth boxes" protocol in multi-camera tracking papers.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import cv2
import numpy as np

from parallax.perception.video import Frame

# COCO classes treated as carried objects for the abandoned-object rule.
CARRIED = {"backpack", "handbag", "suitcase", "bag"}


@dataclass
class Detections:
    xyxy: np.ndarray  # (N, 4)
    scores: np.ndarray  # (N,)
    labels: list[str]
    keypoints: Optional[list[Optional[np.ndarray]]] = None  # per detection (17, 3) when available
    gt_ids: Optional[list[Optional[str]]] = None
    extra: dict = field(default_factory=dict)

    @staticmethod
    def empty() -> "Detections":
        return Detections(np.zeros((0, 4), np.float32), np.zeros((0,), np.float32), [])

    def select(self, mask: np.ndarray) -> "Detections":
        idx = np.where(mask)[0]
        return Detections(
            self.xyxy[idx],
            self.scores[idx],
            [self.labels[i] for i in idx],
            [self.keypoints[i] for i in idx] if self.keypoints is not None else None,
            [self.gt_ids[i] for i in idx] if self.gt_ids is not None else None,
        )

    def __len__(self) -> int:
        return len(self.labels)


class Detector:
    name = "base"

    def detect(self, frame: Frame) -> Detections:  # pragma: no cover
        raise NotImplementedError


class RFDETRDetector(Detector):
    name = "rfdetr"

    def __init__(self, size: str = "base", threshold: float = 0.45, weights: Optional[str] = None):
        try:
            import rfdetr  # noqa: F401
            from rfdetr import RFDETRBase, RFDETRLarge
        except ImportError as e:  # pragma: no cover
            raise RuntimeError("RF-DETR is not installed. Run: pip install 'parallax[perception]'") from e
        cls = RFDETRLarge if size == "large" else RFDETRBase
        self.model = cls(pretrain_weights=weights) if weights else cls()
        self.threshold = threshold
        try:
            from rfdetr.util.coco_classes import COCO_CLASSES

            self.names = COCO_CLASSES
        except Exception:  # pragma: no cover
            self.names = {1: "person", 27: "backpack", 31: "handbag", 33: "suitcase"}

    def detect(self, frame: Frame) -> Detections:  # pragma: no cover
        rgb = cv2.cvtColor(frame.image, cv2.COLOR_BGR2RGB)
        det = self.model.predict(rgb, threshold=self.threshold)
        labels = [self.names.get(int(c), str(int(c))) for c in det.class_id]
        keep = np.array([lbl == "person" or lbl in CARRIED for lbl in labels], dtype=bool)
        out = Detections(det.xyxy.astype(np.float32), det.confidence.astype(np.float32), labels)
        return out.select(keep) if len(out) else out


class MotionDetector(Detector):
    """Foreground blobs from a mixture-of-Gaussians background model.

    Person blobs are moving foreground tall enough to be a person. Static objects are pixels that
    are foreground for the long-memory model but already background for the short-memory model,
    which is the classic dual-background test for left-behind objects.
    """

    name = "motion"

    def __init__(self, min_person_height: int = 40, warmup_frames: int = 15):
        self.long: dict[str, cv2.BackgroundSubtractor] = {}
        self.short: dict[str, cv2.BackgroundSubtractor] = {}
        self.count: dict[str, int] = {}
        self.min_h = min_person_height
        self.warmup = warmup_frames
        self.kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))

    def _models(self, cam: str):
        if cam not in self.long:
            self.long[cam] = cv2.createBackgroundSubtractorMOG2(history=2000, varThreshold=24, detectShadows=False)
            self.short[cam] = cv2.createBackgroundSubtractorMOG2(history=25, varThreshold=24, detectShadows=False)
            self.count[cam] = 0
        return self.long[cam], self.short[cam]

    def detect(self, frame: Frame) -> Detections:
        long_m, short_m = self._models(frame.camera_id)
        self.count[frame.camera_id] += 1
        blur = cv2.GaussianBlur(frame.image, (5, 5), 0)
        fg_long = long_m.apply(blur, learningRate=0.0005 if self.count[frame.camera_id] > self.warmup else -1)
        fg_short = short_m.apply(blur)
        if self.count[frame.camera_id] <= self.warmup:
            return Detections.empty()
        moving = cv2.morphologyEx(fg_short, cv2.MORPH_OPEN, self.kernel)
        moving = cv2.dilate(moving, self.kernel, iterations=2)
        static = cv2.bitwise_and(fg_long, cv2.bitwise_not(cv2.dilate(fg_short, self.kernel, iterations=3)))
        static = cv2.morphologyEx(static, cv2.MORPH_OPEN, self.kernel)
        boxes, scores, labels = [], [], []
        for mask, kind in ((moving, "person"), (static, "object")):
            n, _, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
            for i in range(1, n):
                x, y, w, h, area = stats[i]
                if kind == "person":
                    if h < self.min_h or area < 0.15 * w * h or w > 3.5 * h:
                        continue
                    if w > h * 1.0 and h < self.min_h * 1.5:
                        continue
                    boxes.append([x, y, x + w, y + h])
                    scores.append(min(0.99, 0.5 + area / (w * h + 1e-6) * 0.5))
                    labels.append("person")
                else:
                    if area < 120 or h > self.min_h * 1.2 or w > 4 * h:
                        continue
                    # A still blob is not known to be a bag: it may be a shadow or a person who
                    # stopped. "object" keeps it for the abandoned-object rule on motion-only
                    # sites and lets a mixed site drop it (SidecarWithFallback).
                    boxes.append([x, y, x + w, y + h])
                    scores.append(0.6)
                    labels.append("object")
        if not boxes:
            return Detections.empty()
        return Detections(np.array(boxes, np.float32), np.array(scores, np.float32), labels)


class SidecarDetector(Detector):
    """Ground-truth boxes and keypoints from a sidecar file, with optional noise and dropout."""

    name = "sidecar"

    def __init__(self, jitter: float = 2.0, dropout: float = 0.0, seed: int = 0, static_objects: bool = True):
        self.rng = np.random.default_rng(seed)
        self.jitter = jitter
        self.dropout = dropout
        self.static_objects = static_objects

    def detect(self, frame: Frame) -> Detections:
        if not frame.sidecar:
            return Detections.empty()
        boxes, scores, labels, kps, gts = [], [], [], [], []
        for p in frame.sidecar.get("persons", []):
            if self.dropout and self.rng.random() < self.dropout:
                continue
            b = np.array(p["bbox"], np.float32) + self.rng.normal(0, self.jitter, 4).astype(np.float32)
            boxes.append(b)
            scores.append(0.9)
            labels.append("person")
            k = np.array(p["kps"], np.float32) if p.get("kps") else None
            if k is not None:
                k[:, :2] += self.rng.normal(0, self.jitter * 0.5, (k.shape[0], 2))
            kps.append(k)
            gts.append(p.get("id"))
        if self.static_objects:
            for o in frame.sidecar.get("objects", []):
                if frame.frame_idx >= o["appear_frame"]:
                    boxes.append(np.array(o["bbox"], np.float32))
                    scores.append(0.8)
                    labels.append(o.get("label", "bag"))
                    kps.append(None)
                    gts.append(None)
        if not boxes:
            return Detections.empty()
        return Detections(np.stack(boxes), np.array(scores, np.float32), labels, kps, gts)


class SidecarWithFallback(Detector):
    """Ground-truth boxes where a recording ships them, a real detector everywhere else.

    A site can mix cameras with ground truth (CHIRLA, the synthetic demo) and cameras without it
    (CUHK Avenue). Each frame uses its sidecar when it has one, so identity metrics stay on the
    ground-truth boxes protocol, and the fallback detector otherwise, so no camera goes blind.
    """

    def __init__(self, fallback: Detector):
        self.sidecar = SidecarDetector()
        self.fallback = fallback
        self.name = f"sidecar+{fallback.name}"

    def detect(self, frame: Frame) -> Detections:
        if frame.sidecar is not None:
            return self.sidecar.detect(frame)
        det = self.fallback.detect(frame)
        # The motion detector reports any still foreground blob as a generic "object". As a
        # fallback on real footage those blobs are shadows and pausing people far more often than
        # bags, and they flooded the abandoned-object rule on CUHK Avenue (87 false events in one
        # campus run), so only named carried-object classes are kept here.
        if len(det):
            det = det.select(np.array([lbl != "object" for lbl in det.labels], dtype=bool))
        return det


def build_detector(name: str, min_person_height: int = 40, threshold: float = 0.45, rfdetr_size: str = "base", fallback: Optional[str] = None) -> Detector:
    if name == "rfdetr":
        return RFDETRDetector(rfdetr_size, threshold)
    if name == "sidecar":
        if fallback:
            return SidecarWithFallback(build_detector(fallback, min_person_height, threshold, rfdetr_size))
        return SidecarDetector()
    if name == "motion":
        return MotionDetector(min_person_height)
    raise ValueError(f"unknown detector backend: {name}")
