"""Stage 7: automated annotation. Agents propose, people verify.

There are two kinds of labels, and they are treated differently on purpose.

Perception labels (who is where in each frame) are produced by a pluggable ``Annotator`` and
written as MOT-challenge tracks plus a CVAT-importable archive. Automation is strong here, and
the human job is to correct boxes and identities in CVAT.

Event labels (is this anomalous, and how severe) are scene dependent by definition, so a
machine may only propose them. Every proposal carries a written reason and
``status: proposed``. It becomes a label only when a person accepts it through the review
queue (``parallax data review``). Decisions are appended to ``review_decisions.jsonl`` and
are never overwritten, so the history of who accepted what is preserved.

Output files, per clip:

* ``annotations/mot/<clip_id>.txt``: ``frame,id,x,y,w,h,conf,-1,-1,-1`` with 1-based frames.
* ``annotations/cvat/<clip_id>_mot11.zip``: CVAT "MOT 1.1" import format
  (``gt/gt.txt`` with ``frame,id,x,y,w,h,1,1,1`` and ``gt/labels.txt``).

and for the release:

* ``annotations/review_queue.jsonl``: proposed event labels.
* ``annotations/review_decisions.jsonl``: human decisions, append only.
"""

from __future__ import annotations

import io
import time
import zipfile
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Optional

import cv2
import numpy as np

from parallax.pipelines.data.common import canonical_json, content_hash, read_jsonl, sha256_file, write_jsonl
from parallax.pipelines.data.video import iter_frames

QUEUE_FILE = "annotations/review_queue.jsonl"
DECISIONS_FILE = "annotations/review_decisions.jsonl"


@dataclass
class TrackRow:
    frame: int  # 1-based, as in MOT
    track_id: int
    x: float
    y: float
    w: float
    h: float
    conf: float

    def mot_line(self) -> str:
        return f"{self.frame},{self.track_id},{self.x:.1f},{self.y:.1f},{self.w:.1f},{self.h:.1f},{self.conf:.3f},-1,-1,-1"

    def cvat_line(self) -> str:
        return f"{self.frame},{self.track_id},{self.x:.1f},{self.y:.1f},{self.w:.1f},{self.h:.1f},1,1,1.0"


class Annotator(ABC):
    """Produces perception tracks for one clip. A new instance is used for every clip.

    The interface is streaming, so a long high-resolution clip never has to fit in memory:
    ``start`` is called once, ``update`` once per frame in order, and ``finish`` returns the MOT
    rows with 1-based frame numbers. An annotator that needs the whole clip at once (for
    example one that propagates masks backwards) may buffer inside ``update``.
    """

    name: str = "base"
    label: str = "person"

    def __init__(self, **params: Any):
        self.params = params

    @abstractmethod
    def start(self, fps: float, frame_size: tuple[int, int]) -> None:
        """Prepare for a new clip. ``frame_size`` is (height, width)."""

    @abstractmethod
    def update(self, frame_bgr: np.ndarray) -> None:
        """Consume the next frame of the clip."""

    @abstractmethod
    def finish(self) -> list[TrackRow]:
        """Return the tracks for the clip."""

    def annotate(self, frames: Iterable[np.ndarray], fps: float) -> list[TrackRow]:
        """Convenience wrapper that runs the streaming interface over an iterable of frames."""
        started = False
        for f in frames:
            if not started:
                self.start(fps, f.shape[:2])
                started = True
            self.update(f)
        return self.finish() if started else []

    def describe(self) -> dict[str, Any]:
        return {"annotator": self.name, "params": dict(sorted(self.params.items())), "label": self.label}


def iou_xywh(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    ax2, ay2 = a[0] + a[2], a[1] + a[3]
    bx2, by2 = b[0] + b[2], b[1] + b[3]
    iw = max(0.0, min(ax2, bx2) - max(a[0], b[0]))
    ih = max(0.0, min(ay2, by2) - max(a[1], b[1]))
    inter = iw * ih
    union = a[2] * a[3] + b[2] * b[3] - inter
    return inter / union if union > 0 else 0.0


def merge_close_boxes(boxes: list[tuple[int, int, int, int]], gap: float) -> list[tuple[int, int, int, int]]:
    """Merge boxes whose edges are within ``gap`` pixels of each other, until no pair is that close.

    Background subtraction often splits one moving person into several blobs (torso and legs,
    or the leading and trailing edge of a uniformly coloured coat). Merging close blobs is a
    cheap correction; it can also merge two people walking side by side, which the human
    verification step in CVAT is there to catch.
    """
    out = [list(b) for b in boxes]
    changed = True
    while changed and len(out) > 1:
        changed = False
        for i in range(len(out)):
            for j in range(i + 1, len(out)):
                a, b = out[i], out[j]
                dx = max(0, max(a[0], b[0]) - min(a[0] + a[2], b[0] + b[2]))
                dy = max(0, max(a[1], b[1]) - min(a[1] + a[3], b[1] + b[3]))
                if dx <= gap and dy <= gap:
                    x1, y1 = min(a[0], b[0]), min(a[1], b[1])
                    x2, y2 = max(a[0] + a[2], b[0] + b[2]), max(a[1] + a[3], b[1] + b[3])
                    out[i] = [x1, y1, x2 - x1, y2 - y1]
                    out.pop(j)
                    changed = True
                    break
            if changed:
                break
    return sorted(tuple(b) for b in out)


class GreedyIoUTracker:
    """Associates detections frame to frame by greedy highest-IoU matching.

    Pairs are matched in descending IoU order as long as the IoU is at least ``iou_threshold``.
    A track that is not matched for more than ``max_age`` frames ends. Tracks with fewer than
    ``min_hits`` detections are discarded as noise when the clip finishes.
    """

    def __init__(self, iou_threshold: float = 0.3, max_age: int = 5, min_hits: int = 3):
        self.iou_threshold = iou_threshold
        self.max_age = max_age
        self.min_hits = min_hits
        self.next_id = 1
        self.active: dict[int, dict[str, Any]] = {}
        self.rows: dict[int, list[TrackRow]] = {}

    def update(self, frame_no: int, dets: list[tuple[float, float, float, float, float]]) -> None:
        pairs = []
        for tid, t in self.active.items():
            for j, d in enumerate(dets):
                v = iou_xywh(t["box"], d[:4])
                if v >= self.iou_threshold:
                    pairs.append((v, tid, j))
        pairs.sort(key=lambda p: (-p[0], p[1], p[2]))
        used_t, used_d = set(), set()
        for _v, tid, j in pairs:
            if tid in used_t or j in used_d:
                continue
            used_t.add(tid)
            used_d.add(j)
            self._add(tid, frame_no, dets[j])
        for j, d in enumerate(dets):
            if j not in used_d:
                tid = self.next_id
                self.next_id += 1
                self.active[tid] = {"box": d[:4], "last": frame_no}
                self.rows[tid] = []
                self._add(tid, frame_no, d)
        for tid in [t for t, s in self.active.items() if frame_no - s["last"] > self.max_age]:
            del self.active[tid]

    def _add(self, tid: int, frame_no: int, d: tuple[float, float, float, float, float]) -> None:
        self.active[tid] = {"box": d[:4], "last": frame_no}
        self.rows[tid].append(TrackRow(frame_no, tid, d[0], d[1], d[2], d[3], d[4]))

    def finish(self) -> list[TrackRow]:
        kept = [tid for tid, rows in self.rows.items() if len(rows) >= self.min_hits]
        remap = {tid: i + 1 for i, tid in enumerate(sorted(kept))}
        out = [TrackRow(r.frame, remap[tid], r.x, r.y, r.w, r.h, r.conf) for tid in kept for r in self.rows[tid]]
        out.sort(key=lambda r: (r.frame, r.track_id))
        return out


class MotionAnnotator(Annotator):
    """Baseline that runs anywhere: MOG2 background subtraction plus a greedy IoU tracker.

    It finds moving blobs, not people, so it over-segments groups and misses people standing
    still. That is acceptable for a baseline whose output a person will correct; its job is to
    exercise the whole labelling loop on any machine. The confidence written for each box is
    the fraction of the box covered by foreground pixels.
    """

    name = "motion"

    def __init__(self, min_area_frac: float = 0.002, history: int = 200, var_threshold: float = 25.0,
                 iou_threshold: float = 0.3, max_age: int = 5, min_hits: int = 3, merge_gap_frac: float = 0.03):
        super().__init__(min_area_frac=min_area_frac, history=history, var_threshold=var_threshold,
                         iou_threshold=iou_threshold, max_age=max_age, min_hits=min_hits, merge_gap_frac=merge_gap_frac)

    def start(self, fps: float, frame_size: tuple[int, int]) -> None:
        p = self.params
        self._bg = cv2.createBackgroundSubtractorMOG2(history=int(p["history"]), varThreshold=float(p["var_threshold"]), detectShadows=False)
        self._tracker = GreedyIoUTracker(float(p["iou_threshold"]), int(p["max_age"]), int(p["min_hits"]))
        self._kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        self._min_area = float(p["min_area_frac"]) * frame_size[0] * frame_size[1]
        self._gap = float(p["merge_gap_frac"]) * float(np.hypot(frame_size[0], frame_size[1]))
        self._i = 0

    def update(self, frame_bgr: np.ndarray) -> None:
        mask = self._bg.apply(frame_bgr)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, self._kernel)
        mask = cv2.dilate(mask, self._kernel, iterations=2)
        self._i += 1
        if self._i == 1:
            return  # the background model has nothing to compare against yet
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        boxes = merge_close_boxes([cv2.boundingRect(c) for c in contours], self._gap)
        dets = []
        for x, y, w, h in boxes:
            if w * h < self._min_area:
                continue
            fg = float((mask[y:y + h, x:x + w] > 0).mean())
            dets.append((float(x), float(y), float(w), float(h), round(fg, 3)))
        dets.sort()
        self._tracker.update(self._i, dets)

    def finish(self) -> list[TrackRow]:
        return self._tracker.finish()


_DETECTOR_CACHE: dict[tuple, Any] = {}


def rfdetr_available() -> bool:
    import importlib.util

    return importlib.util.find_spec("rfdetr") is not None


class PerceptionAnnotator(Annotator):
    """Person boxes and tracks from the platform's own shared perception, on CPU or GPU.

    It uses the same detector and tracker classes as the live pipeline (``parallax.perception``):
    a person detector followed by ByteTrack from ``supervision``. With ``detector: auto`` the best
    detector that is installed is chosen in this order: RF-DETR (the production detector), then the
    YOLOX person detector that ships with ``rtmlib`` (ONNX, runs on CPU), then the motion detector.
    Falling back to motion is never silent: a ``RuntimeWarning`` is raised and the detector that
    was really used is written to ``describe()`` so it lands in the release manifest.

    ``stride`` runs the detector on every n-th frame only, which is how a CPU keeps up on long
    clips. The rows keep the real frame numbers, and ByteTrack is told the reduced frame rate.
    """

    name = "perception"

    def __init__(self, detector: str = "auto", threshold: float = 0.3, stride: int = 1, device: str = "cpu",
                 min_hits: int = 3, rfdetr_size: str = "base", min_height_frac: float = 0.0):
        super().__init__(detector=detector, threshold=threshold, stride=stride, device=device, min_hits=min_hits,
                         rfdetr_size=rfdetr_size, min_height_frac=min_height_frac)
        self.resolved = self._resolve(detector)

    def _resolve(self, requested: str) -> str:
        import importlib.util
        import warnings

        if requested != "auto":
            return requested
        if rfdetr_available():
            return "rfdetr"
        if importlib.util.find_spec("rtmlib") is not None:
            return "yolox"
        warnings.warn("neither rfdetr nor rtmlib is installed, so the perception annotator is falling back to the motion "
                      "detector, which finds moving blobs and not people; install 'parallax[perception]'",
                      RuntimeWarning, stacklevel=3)
        return "motion"

    def describe(self) -> dict[str, Any]:
        d = super().describe()
        d["params"]["resolved_detector"] = self.resolved
        return d

    def _build(self):
        from parallax.perception.detectors import YOLOXPersonDetector, build_detector

        p = self.params
        if self.resolved == "motion":
            return build_detector("motion")
        key = (self.resolved, float(p["threshold"]), str(p["device"]), str(p["rfdetr_size"]))
        if key not in _DETECTOR_CACHE:
            if self.resolved == "yolox":
                _DETECTOR_CACHE[key] = YOLOXPersonDetector(float(p["threshold"]), device=str(p["device"]))
            else:
                _DETECTOR_CACHE[key] = build_detector(self.resolved, threshold=float(p["threshold"]), rfdetr_size=str(p["rfdetr_size"]))
        return _DETECTOR_CACHE[key]

    def start(self, fps: float, frame_size: tuple[int, int]) -> None:
        from parallax.perception.tracking import PersonTracker

        self._det = self._build()
        self._fps = fps
        self._stride = max(1, int(self.params["stride"]))
        self._tracker = PersonTracker("bytetrack", frame_rate=max(1.0, fps / self._stride), lost_seconds=1.5)
        if self._tracker.backend != "bytetrack":
            raise RuntimeError(f"ByteTrack is unavailable ({self._tracker.fallback_reason}); refusing to annotate with the weaker IoU tracker")
        self._min_h = float(self.params["min_height_frac"]) * frame_size[0]
        self._i = 0
        self._rows: dict[int, list[TrackRow]] = {}
        self._cam = f"annot-{id(self)}"

    def update(self, frame_bgr: np.ndarray) -> None:
        from parallax.perception.video import Frame

        self._i += 1
        if (self._i - 1) % self._stride:
            return
        det = self._det.detect(Frame(self._cam, self._i - 1, (self._i - 1) / self._fps, frame_bgr, self._fps, None, 0.0))
        if len(det):
            keep = np.array([lbl == "person" and (b[3] - b[1]) >= self._min_h for lbl, b in zip(det.labels, det.xyxy)], dtype=bool)
            det = det.select(keep)
        ids = self._tracker.update(det, (self._i - 1) / self._fps)
        for b, c, tid in zip(det.xyxy, det.scores, ids):
            if int(tid) > 0:
                self._rows.setdefault(int(tid), []).append(
                    TrackRow(self._i, int(tid), float(b[0]), float(b[1]), float(b[2] - b[0]), float(b[3] - b[1]), float(c)))

    def finish(self) -> list[TrackRow]:
        kept = sorted(t for t, r in self._rows.items() if len(r) >= int(self.params["min_hits"]))
        remap = {t: i + 1 for i, t in enumerate(kept)}
        out = [TrackRow(r.frame, remap[t], r.x, r.y, r.w, r.h, r.conf) for t in kept for r in self._rows[t]]
        out.sort(key=lambda r: (r.frame, r.track_id))
        return out


def mask_to_xywh(mask: np.ndarray) -> Optional[tuple[float, float, float, float]]:
    """Tight box (x, y, w, h) around a boolean mask, or None for an empty mask."""
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        return None
    x0, x1, y0, y1 = int(xs.min()), int(xs.max()) + 1, int(ys.min()), int(ys.max()) + 1
    return float(x0), float(y0), float(x1 - x0), float(y1 - y0)


class GroundedSAM2Annotator(Annotator):
    """Open-vocabulary boxes and masks, propagated through the clip with SAM 2 (Grounded SAM 2).

    Grounding DINO finds the prompted classes on the first frame of every chunk, SAM 2 turns those
    boxes into masks and propagates them through the chunk's frames, and each mask becomes a MOT
    row through its tight bounding box. Chunking bounds memory and lets people who enter later be
    found again at the next chunk. An object keeps its id across chunks when its first box in a
    chunk overlaps (IoU at least ``match_iou``) the last box of an object from the previous chunk.

    Persons use ids 1, 2, ...; carried bags, when ``prompts`` contains ``bag.``, use ids from
    ``bag_id_offset`` upward so they can be told apart in the one MOT file.

    The models are imported lazily and need a GPU and checkpoints, so this class runs on the lab
    workstation or on Kaggle (see ``scripts/kaggle_grounded_sam2.py``), not on a laptop. A
    ``backend`` object with the methods of ``GroundedSAM2Backend`` can be passed in, which is how
    the conversion logic is unit tested without any model.
    """

    name = "grounded_sam2"

    def __init__(self, prompts: str = "person.", box_threshold: float = 0.35, text_threshold: float = 0.25, chunk: int = 60,
                 stride: int = 1, match_iou: float = 0.4, min_hits: int = 3, bag_id_offset: int = 10000, device: str = "cuda",
                 sam2_config: str = "configs/sam2.1/sam2.1_hiera_l.yaml", sam2_checkpoint: str = "checkpoints/sam2.1_hiera_large.pt",
                 gdino_model: str = "IDEA-Research/grounding-dino-tiny", backend: Any = None):
        super().__init__(prompts=prompts, box_threshold=box_threshold, text_threshold=text_threshold, chunk=chunk, stride=stride,
                         match_iou=match_iou, min_hits=min_hits, bag_id_offset=bag_id_offset, device=device,
                         sam2_config=sam2_config, sam2_checkpoint=sam2_checkpoint, gdino_model=gdino_model)
        self._backend = backend

    def _get_backend(self):
        if self._backend is None:
            from parallax.pipelines.data.grounded_sam2 import RealGroundedSAM2Backend

            p = self.params
            self._backend = RealGroundedSAM2Backend(p["sam2_config"], p["sam2_checkpoint"], p["gdino_model"], p["device"])
        return self._backend

    def start(self, fps: float, frame_size: tuple[int, int]) -> None:
        self._be = self._get_backend()
        self._stride = max(1, int(self.params["stride"]))
        self._buf: list[tuple[int, np.ndarray]] = []
        self._i = 0
        self._rows: dict[int, list[TrackRow]] = {}
        self._last: dict[int, tuple[float, float, float, float]] = {}
        self._next = {"person": 1, "bag": int(self.params["bag_id_offset"])}

    def update(self, frame_bgr: np.ndarray) -> None:
        self._i += 1
        if (self._i - 1) % self._stride == 0:
            self._buf.append((self._i, frame_bgr.copy()))
        if len(self._buf) >= int(self.params["chunk"]):
            self._flush()

    def _new_id(self, cls: str) -> int:
        v = self._next[cls]
        self._next[cls] += 1
        return v

    def _flush(self) -> None:
        if not self._buf:
            return
        nums, frames = [n for n, _ in self._buf], [f for _, f in self._buf]
        self._buf = []
        p = self.params
        dets = self._be.detect(frames[0], str(p["prompts"]), float(p["box_threshold"]), float(p["text_threshold"]))
        if not dets:
            self._last = {}
            return
        masks = self._be.segment(frames[0], [d["xyxy"] for d in dets])
        init: dict[int, np.ndarray] = {}
        used: set[int] = set()
        offset = int(p["bag_id_offset"])
        for d, m in zip(dets, masks):
            cls = "bag" if d["label"].strip().lower().startswith(("bag", "backpack", "handbag", "suitcase")) else "person"
            box = mask_to_xywh(m)
            best, best_iou = None, float(p["match_iou"])
            if box is not None:
                for tid, last in self._last.items():
                    if tid in used or (tid >= offset) != (cls == "bag"):
                        continue
                    v = iou_xywh(box, last)
                    if v >= best_iou:
                        best, best_iou = tid, v
            tid = best if best is not None else self._new_id(cls)
            used.add(tid)
            init[tid] = m
        self._last = {}
        for local_idx, per_obj in self._be.propagate(frames, init):
            for tid, m in per_obj.items():
                box = mask_to_xywh(m)
                if box is None:
                    continue
                self._last[tid] = box
                self._rows.setdefault(tid, []).append(TrackRow(nums[local_idx], tid, *box, 1.0))

    def finish(self) -> list[TrackRow]:
        self._flush()
        kept = sorted(t for t, r in self._rows.items() if len(r) >= int(self.params["min_hits"]))
        out = [r for t in kept for r in self._rows[t]]
        out.sort(key=lambda r: (r.frame, r.track_id))
        return out


ANNOTATORS: dict[str, type[Annotator]] = {"motion": MotionAnnotator, "perception": PerceptionAnnotator, "grounded_sam2": GroundedSAM2Annotator}


def make_annotator(name: str, params: Optional[dict[str, Any]] = None) -> Annotator:
    if name not in ANNOTATORS:
        raise ValueError(f"unknown annotator '{name}', expected one of {sorted(ANNOTATORS)}")
    return ANNOTATORS[name](**(params or {}))


def write_mot(path: Path, rows: list[TrackRow]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(r.mot_line() + "\n" for r in rows))
    return path


def read_mot(path: Path) -> list[TrackRow]:
    rows = []
    for line in Path(path).read_text().splitlines():
        if not line.strip():
            continue
        f = line.split(",")
        rows.append(TrackRow(int(f[0]), int(f[1]), float(f[2]), float(f[3]), float(f[4]), float(f[5]), float(f[6])))
    return rows


def write_cvat_mot11(path: Path, rows: list[TrackRow], label: str = "person") -> Path:
    """Write a zip that CVAT imports with the "MOT 1.1" format. Timestamps are fixed for reproducibility."""
    path.parent.mkdir(parents=True, exist_ok=True)
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        for name, text in (("gt/gt.txt", "".join(r.cvat_line() + "\n" for r in rows)), ("gt/labels.txt", label + "\n")):
            info = zipfile.ZipInfo(name, date_time=(1980, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            zf.writestr(info, text)
    path.write_bytes(buf.getvalue())
    return path


def propose_events(clip: dict[str, Any], rows: list[TrackRow], annotator: str, cfg: dict[str, Any]) -> list[dict[str, Any]]:
    """Turn tracks into event proposals with a written reason. Proposals are never labels."""
    fps = float(clip["fps"]) or 25.0
    loiter_s = float(cfg.get("loiter_seconds", 20.0))
    fast = float(cfg.get("fast_speed_px_s", 250.0))
    by_track: dict[int, list[TrackRow]] = {}
    for r in rows:
        by_track.setdefault(r.track_id, []).append(r)
    out = []
    for tid in sorted(by_track):
        tr = sorted(by_track[tid], key=lambda r: r.frame)
        f0, f1 = tr[0].frame, tr[-1].frame
        dur = (f1 - f0 + 1) / fps
        found = []
        if dur >= loiter_s:
            found.append(("loitering", f"track {tid} stayed in view for {dur:.1f} s, at or above the {loiter_s:.0f} s loitering threshold"))
        if len(tr) >= 3:
            c = np.array([[r.x + r.w / 2, r.y + r.h / 2, r.frame] for r in tr])
            d = np.hypot(np.diff(c[:, 0]), np.diff(c[:, 1])) / np.maximum(np.diff(c[:, 2]), 1) * fps
            speed = float(np.median(d))
            if speed >= fast:
                found.append(("running", f"track {tid} moved at a median {speed:.0f} px/s, at or above {fast:.0f} px/s"))
        for kind, reason in found:
            body = {"clip_id": clip["clip_id"], "kind": kind, "track_ids": [tid], "frame_start": f0, "frame_end": f1}
            out.append({
                "proposal_id": "prop-" + content_hash(body)[:12],
                **body,
                "reason": reason,
                "proposed_by": annotator,
                "status": "proposed",
            })
    return out


def run_annotate(manifest, work: Path, ingest: dict[str, Any], restore: dict[str, Any] | None,
                 segment: dict[str, Any], split: dict[str, Any]) -> dict[str, Any]:
    cfg = manifest.stage_settings("annotate")
    name = cfg.get("annotator", "motion")
    params = cfg.get("params") or {}
    describe = make_annotator(name, params).describe()
    use_restored = cfg.get("input", "original") == "restored"
    paths = {v["video_id"]: v["path"] for v in ingest["videos"] if v.get("video_id")}
    if use_restored and restore:
        for vid, r in restore["videos"].items():
            if r.get("path"):
                paths[vid] = str(work / r["path"])

    by_video: dict[str, list[dict[str, Any]]] = {}
    for c in segment["clips"]:
        by_video.setdefault(c["video_id"], []).append(c)

    files: dict[str, Any] = {}
    proposals: list[dict[str, Any]] = []
    for vid in sorted(by_video):
        clips = sorted(by_video[vid], key=lambda c: c["start_frame"])
        current: dict[str, Annotator] = {}

        def flush(c: dict[str, Any]) -> None:
            ann = current.pop(c["clip_id"], None)
            rows = ann.finish() if ann is not None else []
            mot = write_mot(work / "annotations" / "mot" / f"{c['clip_id']}.txt", rows)
            cv = write_cvat_mot11(work / "annotations" / "cvat" / f"{c['clip_id']}_mot11.zip", rows, describe["label"])
            files[c["clip_id"]] = {
                "mot": str(mot.relative_to(work)),
                "mot_sha256": sha256_file(mot),
                "cvat": str(cv.relative_to(work)),
                "tracks": len({r.track_id for r in rows}),
                "boxes": len(rows),
                "split": split["assignments"].get(c["clip_id"]),
                "status": "auto_proposed",
            }
            proposals.extend(propose_events(c, rows, name, cfg.get("events") or {}))

        k = 0
        for idx, _ts, frame in iter_frames(paths[vid]):
            while k < len(clips) and idx >= clips[k]["end_frame"]:
                flush(clips[k])
                k += 1
            if k >= len(clips):
                break
            c = clips[k]
            if idx >= c["start_frame"]:
                if c["clip_id"] not in current:
                    current[c["clip_id"]] = make_annotator(name, params)
                    current[c["clip_id"]].start(float(c["fps"]), frame.shape[:2])
                current[c["clip_id"]].update(frame)
        while k < len(clips):
            flush(clips[k])
            k += 1

    proposals.sort(key=lambda p: (p["clip_id"], p["frame_start"], p["kind"], p["proposal_id"]))
    write_jsonl(work / QUEUE_FILE, proposals)
    return {
        "settings": describe,
        "input": "restored" if use_restored else "original",
        "clips": dict(sorted(files.items())),
        "proposals": len(proposals),
        "queue_file": QUEUE_FILE,
        "queue_sha256": sha256_file(work / QUEUE_FILE),
    }


def load_review(release_dir: str | Path) -> list[dict[str, Any]]:
    """Every proposal with its effective status after applying the latest human decision."""
    release_dir = Path(release_dir)
    proposals = read_jsonl(release_dir / QUEUE_FILE)
    latest: dict[str, dict[str, Any]] = {}
    for d in read_jsonl(release_dir / DECISIONS_FILE):
        latest[d["proposal_id"]] = d
    out = []
    for p in proposals:
        d = latest.get(p["proposal_id"])
        if d:
            final = {"accepted": p["kind"], "edited": d.get("final_label"), "rejected": None}[d["decision"]]
            out.append({**p, "status": d["decision"], "final_label": final, "reviewer": d.get("reviewer"),
                        "review_note": d.get("note", "")})
        else:
            out.append({**p, "final_label": None})
    return out


def apply_review(release_dir: str | Path, accept: Iterable[str] = (), reject: Iterable[str] = (),
                 reviewer: str = "", note: str = "", edit: Optional[dict[str, str]] = None,
                 extra: Optional[dict[str, dict[str, Any]]] = None) -> list[dict[str, Any]]:
    """Record human decisions. Only a named reviewer can turn a proposal into a label.

    ``accept`` keeps the proposed class, ``reject`` says the range is normal, and ``edit`` maps a
    proposal id to the class the reviewer chose instead, which must be a schema anomaly class.
    ``extra`` adds fields to a decision record, such as the seconds spent, keyed by proposal id.
    """
    from parallax.core.labels import ANOMALY_CLASSES

    if not reviewer.strip():
        raise ValueError("a reviewer name is required to accept, edit or reject a proposal")
    release_dir = Path(release_dir)
    known = {p["proposal_id"] for p in read_jsonl(release_dir / QUEUE_FILE)}
    accept, reject, edit = list(accept), list(reject), dict(edit or {})
    ids = accept + reject + list(edit)
    repeated = sorted({pid for pid in ids if ids.count(pid) > 1})
    if repeated:
        raise ValueError(f"cannot take more than one decision on a proposal at once: {repeated}")
    unknown = [pid for pid in ids if pid not in known]
    if unknown:
        raise ValueError(f"unknown proposal ids: {unknown}")
    bad = {pid: lab for pid, lab in edit.items() if lab not in ANOMALY_CLASSES}
    if bad:
        raise ValueError(f"an edit must choose a schema anomaly class from {sorted(ANOMALY_CLASSES)}, got {bad}; "
                         "reject the proposal instead if the range is normal")
    path = release_dir / DECISIONS_FILE
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = [(p, "accepted", None) for p in accept] + [(p, "rejected", None) for p in reject] + \
        [(p, "edited", lab) for p, lab in edit.items()]
    written = []
    with path.open("a", encoding="utf-8") as f:
        for pid, decision, label in rows:
            rec = {"proposal_id": pid, "decision": decision, "reviewer": reviewer, "note": note, "ts": time.time(),
                   **({"final_label": label} if label else {}), **((extra or {}).get(pid) or {})}
            f.write(canonical_json(rec) + "\n")
            written.append(rec)
    return written


def review_status_counts(release_dir: str | Path) -> dict[str, int]:
    counts: dict[str, int] = {"proposed": 0, "accepted": 0, "edited": 0, "rejected": 0}
    for p in load_review(release_dir):
        counts[p["status"]] = counts.get(p["status"], 0) + 1
    return counts
