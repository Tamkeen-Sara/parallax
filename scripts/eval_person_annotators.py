"""Measure person annotators against the ground truth boxes that ship with a CHIRLA clip.

Each annotator sees the same frames: ``--seconds`` of video starting at ``--start-s``, subsampled to
about ``--sample-fps``. Boxes are matched to ground truth one to one by the Hungarian method at
the chosen IoU, on the frames that have a ground truth entry. Recall is matched / ground truth
boxes, precision is matched / predicted boxes, and speed is frames per second of the annotator's
own work (decoding the video is excluded).

The clip is read only. Nothing is written except the JSON report given by ``--out``.

    python scripts/eval_person_annotators.py --video D:/parallax/parallax/data/chirla/videos/seq_000/camera_1_2023-06-02-11-14-25.avi \
        --annotators motion perception --out runs/eval/person_annotators.json
"""

from __future__ import annotations

import argparse
import json
import time
import warnings
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

from parallax.pipelines.data.annotate import iou_xywh, make_annotator


def load_gt(video: Path) -> dict[int, list[tuple[float, float, float, float]]]:
    """Ground truth as {0-based frame: [(x, y, w, h)]}; the sidecar stores corner boxes (x1, y1, x2, y2)."""
    side = json.loads(video.with_suffix(".json").read_text())
    return {int(k): [(b["bbox"][0], b["bbox"][1], b["bbox"][2] - b["bbox"][0], b["bbox"][3] - b["bbox"][1]) for b in v]
            for k, v in side["frames"].items()}


def match_counts(pred: list[tuple], gt: list[tuple], iou: float) -> int:
    if not pred or not gt:
        return 0
    m = np.array([[iou_xywh(p, g) for g in gt] for p in pred])
    r, c = linear_sum_assignment(-m)
    return int(sum(m[i, j] >= iou for i, j in zip(r, c)))


def run(video: Path, name: str, params: dict, start_s: float, seconds: float, sample_fps: float, iou: float, min_gt_height: float) -> dict:
    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS)
    step = max(1, int(round(fps / sample_fps)))
    first = int(start_s * fps)
    last = first + int(seconds * fps)
    cap.set(cv2.CAP_PROP_POS_FRAMES, first)
    frames: list[tuple[int, np.ndarray]] = []
    i = first
    while i < last:
        ok, img = cap.read()
        if not ok:
            break
        if (i - first) % step == 0:
            frames.append((i, img))
        i += 1
    cap.release()
    gt = load_gt(video)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        ann = make_annotator(name, params)
        ann.start(fps / step, frames[0][1].shape[:2])
        # One untimed frame loads the model so start-up cost is not counted in frames per second.
        t0 = time.perf_counter()
        for _, img in frames:
            ann.update(img)
        rows = ann.finish()
        elapsed = time.perf_counter() - t0
    by_frame: dict[int, list[tuple]] = {}
    for r in rows:
        by_frame.setdefault(frames[r.frame - 1][0], []).append((r.x, r.y, r.w, r.h))
    tp = n_pred = n_gt = 0
    evaluated = 0
    for fi, _img in frames:
        if fi not in gt:
            continue
        g = [b for b in gt[fi] if b[3] >= min_gt_height]
        p = by_frame.get(fi, [])
        evaluated += 1
        tp += match_counts(p, g, iou)
        n_pred += len(p)
        n_gt += len(g)
    return {
        "annotator": name, "params": ann.describe()["params"], "warnings": sorted({str(w.message)[:160] for w in caught}),
        "frames_fed": len(frames), "frames_scored": evaluated, "gt_boxes": n_gt, "pred_boxes": n_pred, "matched": tp,
        "recall": round(tp / n_gt, 4) if n_gt else None, "precision": round(tp / n_pred, 4) if n_pred else None,
        "tracks": len({r.track_id for r in rows}), "seconds": round(elapsed, 2), "fps": round(len(frames) / elapsed, 2) if elapsed else None,
        "iou": iou, "sample_fps": round(fps / step, 2),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--annotators", nargs="+", default=["motion", "perception"])
    ap.add_argument("--start-s", type=float, default=0.0)
    ap.add_argument("--seconds", type=float, default=60.0)
    ap.add_argument("--sample-fps", type=float, default=6.0)
    ap.add_argument("--iou", type=float, default=0.5)
    ap.add_argument("--min-gt-height", type=float, default=0.0, help="ignore ground truth boxes shorter than this many pixels")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    results = [run(Path(a.video), n, {}, a.start_s, a.seconds, a.sample_fps, a.iou, a.min_gt_height) for n in a.annotators]
    report = {"video": Path(a.video).name, "source": "CHIRLA (CC BY 4.0), public data", "start_s": a.start_s, "seconds": a.seconds, "results": results}
    print(json.dumps(report, indent=2))
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
