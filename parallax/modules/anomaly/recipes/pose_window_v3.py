"""Fall feature recipe ``pose-window-v3`` from the Module 1 notebook (parallax-version-2, Part C).

The export cell copies this file into the ``anomaly/fall`` bundle as ``features.py``, so the
runtime computes exactly the features the classifier was trained on. It is a direct port of the
notebook's ``frame_geometry`` and ``window_features``.

Per frame, five room-invariant signals are read from the person's COCO-17 keypoints and box:
torso angle from vertical (0 upright, 1 horizontal), box aspect ratio, head height above the hip
relative to box height, hip height relative to frame height, and box height relative to frame
height. Over the window each signal gives six statistics (mean, min, max, first-quarter mean,
last-quarter mean and their difference), followed by the peak downward hip speed in body heights
per second, the largest frame-to-frame change in torso angle, and the share of frames with a
readable torso: 33 values. Missing values stay NaN; the histogram gradient boosting classifier
the notebook trains handles them natively.
"""

from __future__ import annotations

import math
import warnings
from typing import Optional

import numpy as np

CONF = 0.3


def frame_geometry(kp: np.ndarray, box: np.ndarray, H: float, c: float = CONF) -> np.ndarray:
    def mid(a: int, b: int):
        pts = [p[:2] for p in (kp[a], kp[b]) if np.isfinite(p[2]) and p[2] >= c]
        return np.mean(pts, 0) if pts else None

    sh, hp = mid(5, 6), mid(11, 12)
    head = kp[0, :2] if np.isfinite(kp[0, 2]) and kp[0, 2] >= c else sh
    bw, bh = (box[2] - box[0], box[3] - box[1]) if np.all(np.isfinite(box)) else (np.nan, np.nan)
    torso = np.nan
    if sh is not None and hp is not None:
        dx, dy = sh[0] - hp[0], hp[1] - sh[1]
        torso = min(abs(math.atan2(dx, dy)) / (math.pi / 2), 2.0)
    head_hip = (hp[1] - head[1]) / bh if (hp is not None and head is not None and bh and np.isfinite(bh)) else np.nan
    hip_y = hp[1] / H if hp is not None else np.nan
    return np.array([torso, bw / bh if bh else np.nan, head_hip, hip_y, bh / H if bh else np.nan], np.float32)


def window_features(geo: np.ndarray, fps_eff: float) -> np.ndarray:
    T = len(geo)
    q = max(1, T // 4)
    feats: list[float] = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        for j in range(geo.shape[1]):
            x = geo[:, j]
            feats += [np.nanmean(x), np.nanmin(x), np.nanmax(x), np.nanmean(x[:q]), np.nanmean(x[-q:]), np.nanmean(x[-q:]) - np.nanmean(x[:q])]
        hip, bh = geo[:, 3], np.nanmedian(geo[:, 4])
        v = np.diff(hip) * fps_eff / (bh if bh and np.isfinite(bh) else np.nan)
        feats += [
            np.nanmax(v) if np.isfinite(v).any() else np.nan,
            np.nanmax(np.diff(geo[:, 0])) if T > 1 and np.isfinite(np.diff(geo[:, 0])).any() else np.nan,
            np.isfinite(geo[:, 0]).mean(),
        ]
    return np.array(feats, np.float32)


def extract(keypoints: list[Optional[np.ndarray]], boxes: list[list[float]], fps: float, frame_h: Optional[int] = None) -> np.ndarray:
    """The runtime's entry point: one window of a person's keypoints and boxes, sampled at ``fps``."""
    kps = [np.asarray(k, np.float32) if k is not None else np.full((17, 3), np.nan, np.float32) for k in keypoints]
    bx = [np.asarray(b, np.float32) for b in boxes]
    H = float(frame_h) if frame_h else np.nan
    geo = np.stack([frame_geometry(k, b, H) for k, b in zip(kps, bx)]) if kps else np.zeros((0, 5), np.float32)
    return window_features(geo, fps)
