"""Load an ``anomaly/fall`` bundle with the live Tier 2 runtime and score known cases.

Three checks, all through ``FallSpecialist``, the class the live pipeline uses:

1. one synthetic window of a person lying on the floor and one of a person standing,
2. the fall in the synthetic demo footage (camera 3, day 2): the fallen person's ground-truth
   keypoints and boxes, sampled at the platform's pose rate, scored the way Tier 2 scores a flag
   (``score_track``: windows of the bundle's length with its persistence rule),
3. the same person walking upright before the fall, as a control.

Usage, from the repository root::

    python scripts/module1/check_fall_bundle.py artifacts/anomaly/fall/<version> [--fps 5]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from parallax.modules.anomaly.module import FallSpecialist

DEMO_SIDECAR = Path("data/demo/videos/cam03_20260902T090000.json")


def synthetic_person(T: int, lying: bool, seed: int = 0, fall_at: int | None = None) -> tuple[list[np.ndarray], list[list[float]]]:
    """The same synthetic poses as tests/test_module1_v3_export.py, in a 640 by 480 frame.

    With ``fall_at`` the person stands until that sample and lies from then on, which is the
    transition a fall classifier trained on Le2i fall intervals looks for.
    """
    rng = np.random.default_rng(seed)
    kps, boxes = [], []
    for t in range(T):
        k = np.zeros((17, 3), np.float32)
        k[:, 2] = 0.9
        if (lying if fall_at is None else t >= fall_at):
            k[5:7, :2], k[11:13, :2], k[0, :2] = [200, 400], [300, 405], [150, 398]
            boxes.append([140, 380, 360, 430])
        else:
            k[5:7, :2], k[11:13, :2], k[0, :2] = [250, 200], [252, 300], [250, 160]
            boxes.append([220, 150, 290, 420])
        k[:, :2] += rng.normal(0, 2, (17, 2))
        kps.append(k)
    return kps, boxes


def demo_track(sidecar: Path, fps: float, t_from: float, t_to: float, person: str) -> tuple[list[np.ndarray], list[list[float]], int]:
    """One person's ground-truth keypoints and boxes from a demo sidecar, sampled at ``fps``."""
    d = json.loads(sidecar.read_text())
    src_fps = float(d["fps"])
    step = max(1, int(round(src_fps / fps)))
    kps, boxes = [], []
    for f in range(int(t_from * src_fps), int(t_to * src_fps), step):
        g = next((p for p in d["frames"].get(str(f), []) if p["id"] == person), None)
        if g is None:
            continue
        kps.append(np.array(g["kps"], np.float32))
        boxes.append(list(g["bbox"]))
    return kps, boxes, int(d["height"])


def check(bundle_dir: Path, fps: float = 5.0) -> dict:
    spec = FallSpecialist(bundle_dir)
    out: dict = {"specialist": spec.name, "threshold": spec.threshold, "persistence_windows": spec.persistence, "window_seconds": spec.window_seconds, "fps": fps}
    T = max(3, int(round((spec.window_seconds or 2.0) * fps)))
    out["synthetic_lying_window"] = round(spec.probability(*synthetic_person(T, True), fps, 480)[0], 4)
    out["synthetic_upright_window"] = round(spec.probability(*synthetic_person(T, False, 1), fps, 480)[0], 4)
    out["synthetic_upright_to_lying_window"] = round(spec.probability(*synthetic_person(T, False, 2, fall_at=T // 2), fps, 480)[0], 4)
    if DEMO_SIDECAR.exists():
        d = json.loads(DEMO_SIDECAR.read_text())
        ev = next(e for e in d["events"] if e["kind"] == "fall")
        t = float(ev["ts_offset"])
        # Tier 1 flags shortly after the fall starts; Tier 2 looks about two seconds later.
        kps, boxes, H = demo_track(DEMO_SIDECAR, fps, t - 2.0, t + 4.0, ev["person"])
        p, info = spec.score_track(kps, boxes, fps, H)
        out["demo_fall"] = {"person": ev["person"], "samples": len(boxes), "p_fall": round(p, 4), "above_threshold": p >= spec.threshold, "window_scores": info.get("window_scores")}
        kps, boxes, H = demo_track(DEMO_SIDECAR, fps, t - 6.0, t - 0.2, ev["person"])
        p, info = spec.score_track(kps, boxes, fps, H)
        out["demo_walking_before_fall"] = {"samples": len(boxes), "p_fall": round(p, 4), "above_threshold": p >= spec.threshold, "window_scores": info.get("window_scores")}
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("bundle_dir", type=Path)
    ap.add_argument("--fps", type=float, default=5.0, help="pose samples per second (the platform default is 5)")
    a = ap.parse_args()
    print(json.dumps(check(a.bundle_dir, a.fps), indent=2, default=str))
