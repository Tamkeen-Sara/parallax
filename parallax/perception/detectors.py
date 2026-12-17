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


def tile_boxes(width: int, height: int, rows: int, cols: int, overlap: float) -> list[tuple[int, int, int, int]]:
    """Overlapping crops that cover a frame: (x0, y0, x1, y1) in pixels, row by row."""
    tw = width / (cols - overlap * (cols - 1)) if cols > 1 else width
    th = height / (rows - overlap * (rows - 1)) if rows > 1 else height
    out = []
    for r in range(rows):
        for c in range(cols):
            x0 = int(round(c * tw * (1 - overlap))) if cols > 1 else 0
            y0 = int(round(r * th * (1 - overlap))) if rows > 1 else 0
            out.append((min(x0, max(0, width - 1)), min(y0, max(0, height - 1)), min(width, int(round(x0 + tw))), min(height, int(round(y0 + th)))))
    return out


class SlicedDetector(Detector):
    """Runs a detector on overlapping crops of the frame, and on the whole frame, and merges the results.

    A detector looks at a downscaled copy of the frame (RF-DETR base sees 560 pixels). In a classroom
    the people in the back rows and at the sides are tiny at that size and are missed, and two people
    sitting close together can come out as one box. A crop of a quarter of the frame is scaled up
    instead of down, so those people are seen at several times the resolution. The whole frame is
    kept too, so a person larger than a crop is still found whole.

    The merge removes duplicates (the same person found in two crops) with a score ordered overlap
    test, and drops a box that is cut by an inner crop edge when a better box already covers most
    of it. Cost is one detector run per crop plus one for the whole frame.
    """

    def __init__(self, base: Detector, rows: int = 2, cols: int = 2, overlap: float = 0.2, include_full: bool = True, iou: float = 0.5):
        self.base, self.rows, self.cols, self.overlap, self.include_full, self.iou = base, rows, cols, overlap, include_full, iou
        self.name = f"{base.name}+tiles{cols}x{rows}"

    def detect(self, frame: Frame) -> Detections:
        import dataclasses

        h, w = frame.image.shape[:2]
        crops = [(0, 0, w, h)] if self.include_full else []
        crops += tile_boxes(w, h, self.rows, self.cols, self.overlap)
        boxes, scores, labels, cut = [], [], [], []
        for x0, y0, x1, y1 in crops:
            sub = dataclasses.replace(frame, image=frame.image[y0:y1, x0:x1])
            d = self.base.detect(sub)
            tw, th = x1 - x0, y1 - y0
            for b, s, lab in zip(d.xyxy, d.scores, d.labels):
                edge = (x0 > 0 and b[0] <= 2) or (y0 > 0 and b[1] <= 2) or (x1 < w and b[2] >= tw - 2) or (y1 < h and b[3] >= th - 2)
                boxes.append([b[0] + x0, b[1] + y0, b[2] + x0, b[3] + y0])
                scores.append(float(s))
                labels.append(lab)
                cut.append(bool(edge))
        if not boxes:
            return Detections.empty()
        boxes_a, scores_a, cut_a = np.asarray(boxes, np.float32), np.asarray(scores, np.float32), list(cut)
        boxes_a, scores_a, labels, cut_a = fuse_split_boxes(boxes_a, scores_a, labels, cut_a)
        keep = merge_boxes(boxes_a, scores_a, labels, cut_a, self.iou)
        return Detections(boxes_a[keep], scores_a[keep], [labels[i] for i in keep])


def fuse_split_boxes(boxes: np.ndarray, scores: np.ndarray, labels: list[str], cut: list[bool], gap_tol: float = 4.0, overlap_thr: float = 0.5, cover_thr: float = 0.5) -> tuple[np.ndarray, np.ndarray, list[str], list[bool]]:
    """Union pairs of same-label boxes that were each cut by a crop edge and are the same split
    person, such as a person's head and torso in one tile and their legs in the one below. Two tiles
    overlap by default, so the two fragments usually share some pixels rather than sitting exactly
    flush; a box pair counts as one split person either when their overlap covers most of the smaller
    one (the usual case, from the shared strip between tiles) or, with no tile overlap configured,
    when they sit flush against each other across the cut edge. Plain IoU-based NMS misses both
    cases, since two stacked fragments of one person overlap far less than two duplicate boxes of the
    whole person do. Runs to a fixed point so a box split across two tile borders (four tiles meeting
    at a point) still fuses into one.
    """
    boxes, scores, labels, cut = list(boxes), list(scores), list(labels), list(cut)
    changed = True
    while changed:
        changed = False
        n = len(boxes)
        for i in range(n):
            if not cut[i]:
                continue
            for j in range(n):
                if i == j or not cut[j] or labels[i] != labels[j]:
                    continue
                a, b = boxes[i], boxes[j]
                if _same_split_person(a, b, gap_tol, overlap_thr, cover_thr):
                    fused = [min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3])]
                    keep_idx, drop_idx = (i, j) if i < j else (j, i)
                    boxes[keep_idx] = fused
                    scores[keep_idx] = max(scores[i], scores[j])
                    del boxes[drop_idx], scores[drop_idx], labels[drop_idx], cut[drop_idx]
                    changed = True
                    break
            if changed:
                break
    return np.asarray(boxes, np.float32).reshape(-1, 4), np.asarray(scores, np.float32), labels, cut


def _same_split_person(a: list[float], b: list[float], gap_tol: float, overlap_thr: float, cover_thr: float) -> bool:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    if inter > 0:
        area_a = (a[2] - a[0]) * (a[3] - a[1])
        area_b = (b[2] - b[0]) * (b[3] - b[1])
        if min(area_a, area_b) > 0 and inter / min(area_a, area_b) >= cover_thr:
            return True
    vgap = b[1] - a[3]
    if -gap_tol <= vgap <= gap_tol and _axis_overlap(a, b, axis=0) >= overlap_thr:
        return True
    hgap = b[0] - a[2]
    if -gap_tol <= hgap <= gap_tol and _axis_overlap(a, b, axis=1) >= overlap_thr:
        return True
    return False


def _axis_overlap(a: list[float], b: list[float], axis: int) -> float:
    """Fraction of the narrower box's extent, on the axis perpendicular to the split, that the two
    boxes share. High for a head/torso box above a legs box from the same person, low for two
    unrelated people who happen to be cut by the same tile edge."""
    if axis == 0:
        lo, hi, span = max(a[0], b[0]), min(a[2], b[2]), min(a[2] - a[0], b[2] - b[0])
    else:
        lo, hi, span = max(a[1], b[1]), min(a[3], b[3]), min(a[3] - a[1], b[3] - b[1])
    return max(0.0, hi - lo) / span if span > 0 else 0.0


def merge_boxes(boxes: np.ndarray, scores: np.ndarray, labels: list[str], cut: list[bool], iou_thr: float = 0.5, cut_cover: float = 0.6) -> list[int]:
    """Indices to keep: drop a cut box that a bigger same-label box already covers (such as the
    whole-frame pass seeing the same person that a tile fragment also found), then greedy NMS by
    score for ordinary duplicates. The covering check runs by box area, not by score order: a tile
    fragment of a small, far person often scores higher than the whole-frame box of the same person,
    so an order keyed on score alone would keep both."""
    area = np.maximum(0.0, boxes[:, 2] - boxes[:, 0]) * np.maximum(0.0, boxes[:, 3] - boxes[:, 1])
    n = len(boxes)
    absorbed = [False] * n
    for i in range(n):
        if not cut[i] or area[i] <= 0:
            continue
        for j in range(n):
            if i == j or labels[i] != labels[j] or area[j] <= area[i]:
                continue
            ix = max(0.0, min(boxes[i, 2], boxes[j, 2]) - max(boxes[i, 0], boxes[j, 0]))
            iy = max(0.0, min(boxes[i, 3], boxes[j, 3]) - max(boxes[i, 1], boxes[j, 1]))
            if (ix * iy) / area[i] >= cut_cover:
                absorbed[i] = True
                break
    order = [i for i in np.argsort(-scores) if not absorbed[i]]
    kept: list[int] = []
    for i in order:
        drop = False
        for j in kept:
            ix = max(0.0, min(boxes[i, 2], boxes[j, 2]) - max(boxes[i, 0], boxes[j, 0]))
            iy = max(0.0, min(boxes[i, 3], boxes[j, 3]) - max(boxes[i, 1], boxes[j, 1]))
            inter = ix * iy
            union = area[i] + area[j] - inter
            if labels[i] == labels[j] and union > 0 and inter / union >= iou_thr:
                drop = True
                break
        if not drop:
            kept.append(int(i))
    return sorted(kept)


class YOLOXPersonDetector(Detector):
    """YOLOX-m person detector from ``rtmlib`` (Apache-2.0), ONNX Runtime, runs on CPU.

    This is the detector RTMPose itself is paired with in rtmlib, so it is already part of the
    platform's perception dependencies. The published ONNX file has non maximum suppression built
    in and returns boxes, scores and class ids; rtmlib's own wrapper drops the scores, which the
    tracker needs, so the model is called directly and the person class (id 0) is kept. Weights
    are downloaded by ``rtmlib`` on first use and cached.
    """

    name = "yolox"
    DEFAULT_MODEL = "https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/onnx_sdk/yolox_m_8xb8-300e_humanart-c2c7a14a.zip"

    def __init__(self, threshold: float = 0.3, model: Optional[str] = None, device: str = "cpu", input_size: int = 640, nms_thr: float = 0.45):
        try:
            from rtmlib import YOLOX
        except ImportError as e:  # pragma: no cover
            raise RuntimeError("rtmlib is not installed. Run: pip install 'parallax[perception]'") from e
        self.model = YOLOX(onnx_model=model or self.DEFAULT_MODEL, model_input_size=(input_size, input_size), score_thr=threshold, nms_thr=nms_thr, backend="onnxruntime", device=device)
        self.threshold = threshold
        self.nms_thr = nms_thr

    def detect(self, frame: Frame) -> Detections:
        m = self.model
        img, ratio = m.preprocess(frame.image)
        dets, labels = m.inference(img)
        dets, labels = dets[0], labels[0]
        keep = (labels == 0) & (dets[:, 4] >= self.threshold)
        if not keep.any():
            return Detections.empty()
        h, w = frame.image.shape[:2]
        boxes = (dets[keep, :4] / ratio).astype(np.float32)
        boxes[:, [0, 2]] = boxes[:, [0, 2]].clip(0, w)
        boxes[:, [1, 3]] = boxes[:, [1, 3]].clip(0, h)
        return Detections(boxes, dets[keep, 4].astype(np.float32), ["person"] * int(keep.sum()))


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
    if name == "yolox":
        return YOLOXPersonDetector(threshold)
    if name == "sidecar":
        if fallback:
            return SidecarWithFallback(build_detector(fallback, min_person_height, threshold, rfdetr_size))
        return SidecarDetector()
    if name == "motion":
        return MotionDetector(min_person_height)
    raise ValueError(f"unknown detector backend: {name}")
