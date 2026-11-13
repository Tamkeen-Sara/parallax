"""Event Records and gold labels for clips of public anomaly datasets (CUHK Avenue and Le2i falls).

These records exist to measure the Module 1 label tasks against ground truth that people made,
which campus footage does not have. Each video is cut into fixed windows. For every window:

* tracks come from the CPU ``motion`` annotator (background subtraction and a greedy tracker),
  summarised the same way ``clip_records_from_release`` does, so the rule proposer and the
  judge rules read what they would read on a release;
* the gold label comes from the dataset's own annotation, and a window is given a gold label only
  when the annotation is clear. A window that holds only a few annotated frames (a fall that
  starts in the last third of a second, an event that ends right after the window starts) is left
  out and counted, because calling it normal or abnormal would be a guess.

Avenue labels are frame level and binary (``0`` normal, ``1`` abnormal), so its abnormal windows
have the gold class ``unknown`` (the data mapping says so); only Le2i can say which kind of
anomaly it is (``fall``). Frames are read from the videos and never written back to them.
"""

from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path
from typing import Any, Optional

import cv2

from parallax.pipelines.annotation.chunks import plan_chunks
from parallax.pipelines.annotation.event_record import build_record, scene_summary, track_summary
from parallax.pipelines.data.annotate import MotionAnnotator

# A window is abnormal (or a fall) when at least this many of its frames are annotated so, and
# normal when none are. Anything between is left out of the gold set.
AVENUE_MIN_ABNORMAL_FRAMES = 25  # one second at 25 frames per second
LE2I_MIN_FALL_FRAMES = 8  # one third of a second at 24 frames per second
FAST_SPEED_FRACTION_OF_WIDTH = 0.39  # 250 px/s on a 640 px wide frame, scaled to the frame width


def avenue_frame_labels(csv_path: str | Path) -> dict[str, dict[int, int]]:
    """Frame level labels per test video, ``{"01": {0: 0, 1: 0, ...}}``."""
    out: dict[str, dict[int, int]] = defaultdict(dict)
    with open(csv_path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            out[f"{int(row['video']):02d}"][int(row["frame"])] = int(row["label"])
    return dict(out)


def le2i_fall_range(txt_path: str | Path) -> Optional[tuple[int, int]]:
    """First and last fall frame from a Le2i annotation file (its first two lines), or None for a video with no fall."""
    lines = Path(txt_path).read_text(encoding="utf-8").splitlines()
    a, b = int(lines[0]), int(lines[1])
    return (a, b) if a > 0 and b > 0 else None


def motion_tracks(video_path: str | Path, start_frame: int, end_frame: int, camera_id: str, tag: str) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Run the CPU motion annotator over frames ``[start_frame, end_frame)`` and summarise each track."""
    cap = cv2.VideoCapture(str(video_path))
    try:
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
        frames = []
        for _ in range(end_frame - start_frame):
            ok, img = cap.read()
            if not ok:
                break
            frames.append(img)
    finally:
        cap.release()
    if not frames:
        return [], {"fps": fps, "frames": 0}
    ann = MotionAnnotator()
    rows = ann.annotate(frames, fps)
    by_track: dict[int, list[tuple[float, float, float, float, float]]] = defaultdict(list)
    for r in rows:
        by_track[r.track_id].append(((r.frame - 1) / fps, r.x, r.y, r.x + r.w, r.y + r.h))
    tracks = [track_summary(f"{camera_id}:{tid}:{tag}", camera_id, boxes, fps)
              for tid, boxes in sorted(by_track.items()) if len(boxes) >= 2]
    return tracks, {"fps": fps, "frames": len(frames), "width": frames[0].shape[1], "height": frames[0].shape[0]}


def _record(video_key: str, video_path: Path, start_f: int, end_f: int, fps: float, camera_id: str, dataset: str, site: str) -> dict[str, Any]:
    tracks, info = motion_tracks(video_path, start_f, end_f, camera_id, f"{video_key}@{start_f}")
    width = info.get("width") or 640
    scene = scene_summary(camera_id, site, None, {"baseline": {"fast_speed_px_s": round(FAST_SPEED_FRACTION_OF_WIDTH * width)}})
    ref = {"clip_id": f"{dataset}:{video_key}:{start_f}", "video_id": video_key, "start_frame": start_f, "end_frame": end_f,
           "start_s": round(start_f / fps, 3), "end_s": round(end_f / fps, 3)}
    return build_record("clip", [ref], scene, tracks, "public", dataset, built_by={"tracks": {"annotator": "motion"}})


def _windows(n_frames: int, fps: float, clip_s: float) -> list[tuple[int, int]]:
    out = []
    for a, b in plan_chunks(n_frames / fps, clip_s):
        out.append((int(round(a * fps)), min(n_frames, int(round(b * fps)))))
    return out


def avenue_clips(root: str | Path, clip_s: float = 10.0, limit_videos: Optional[int] = None) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]], dict[str, Any]]:
    """Records, gold and bookkeeping for Avenue's 21 test videos cut into ``clip_s`` second windows."""
    root = Path(root)
    labels = avenue_frame_labels(root / "frame_labels.csv")
    records, gold, left_out = [], {}, 0
    paths = {}
    for vid in sorted(labels)[:limit_videos]:
        path = root / "testing_videos" / f"{vid}.avi"
        cap = cv2.VideoCapture(str(path))
        n, fps = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), cap.get(cv2.CAP_PROP_FPS) or 25.0
        cap.release()
        for a, b in _windows(n, fps, clip_s):
            vals = [labels[vid].get(f) for f in range(a, b)]
            if any(v is None for v in vals):
                left_out += 1
                continue
            abnormal = sum(vals)
            if abnormal == 0:
                g = "normal"
            elif abnormal >= AVENUE_MIN_ABNORMAL_FRAMES:
                g = "unknown"
            else:
                left_out += 1
                continue
            rec = _record(vid, path, a, b, fps, "avenue_walkway", "cuhk_avenue", "cuhk_avenue")
            records.append(rec)
            gold[rec["record_id"]] = {"gold": g, "dataset": "cuhk_avenue", "video": vid, "abnormal_frames": abnormal,
                                      "frames": b - a, "start_s": rec["unit"]["refs"][0]["start_s"]}
            paths[vid] = path
    return records, gold, {"left_out_ambiguous_windows": left_out, "video_paths": {k: str(v) for k, v in paths.items()}}


def le2i_clips(root: str | Path, clip_s: float = 5.0, limit_videos: Optional[int] = None) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]], dict[str, Any]]:
    """Records, gold and bookkeeping for Le2i's videos cut into ``clip_s`` second windows."""
    root = Path(root)
    records, gold, left_out = [], {}, 0
    paths = {}
    for path in sorted(root.glob("*/video_*.avi"))[:limit_videos]:
        fall = le2i_fall_range(path.with_suffix(".txt"))
        cap = cv2.VideoCapture(str(path))
        n, fps = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), cap.get(cv2.CAP_PROP_FPS) or 25.0
        cap.release()
        key = f"{path.parent.name}/{path.stem}"
        for a, b in _windows(n, fps, clip_s):
            overlap = 0 if fall is None else max(0, min(b - 1, fall[1]) - max(a, fall[0]) + 1)
            if overlap == 0:
                g = "normal"
            elif overlap >= LE2I_MIN_FALL_FRAMES:
                g = "fall"
            else:
                left_out += 1
                continue
            rec = _record(key, path, a, b, fps, "le2i_" + path.parent.name, "le2i_fall", "le2i_fall")
            records.append(rec)
            gold[rec["record_id"]] = {"gold": g, "dataset": "le2i_fall", "video": key, "abnormal_frames": overlap,
                                      "frames": b - a, "start_s": rec["unit"]["refs"][0]["start_s"]}
            paths[key] = path
    return records, gold, {"left_out_ambiguous_windows": left_out, "video_paths": {k: str(v) for k, v in paths.items()}}
