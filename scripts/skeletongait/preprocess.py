"""Skeleton maps for the SkeletonGait gait bundle.

Derived from OpenGait (``datasets/pretreatment_heatmap.py`` and ``BaseSilCuttingTransform``,
https://github.com/ShiqiYu/OpenGait), whose code is released for academic use only. This file
is copied into the ``reid/gait`` bundle by ``export.py`` and is not covered by the Apache-2.0
licence of the Parallax repository.

``prepare`` turns COCO-17 keypoints in image pixels, shape ``[T, 17, 3]`` (x, y, confidence),
into the model input ``[1, T, 2, 64, 44]``: per frame, a limb map and a joint map, rendered the
way OpenGait renders GREW, Gait3D and CCPG poses before training. The steps are:

1. Centre on the hips and scale each frame so the body spans two thirds of a 128 pixel canvas.
2. Draw a Gaussian (sigma 8) for every limb into one map and for every joint into another, with
   each keypoint's confidence as its peak.
3. Pass each map through matplotlib's grey colour table and back to 8 bits, as OpenGait does.
4. Crop the rows that contain the skeleton, take a square around the centre and resize it to
   64 by 64 with area interpolation.
5. Cut 10 columns from each side (64 to 44) and scale to [0, 1].

OpenGait also fills keypoints that are exactly zero with a k-nearest-neighbour imputer. Pose
estimators used here report missing joints with a low confidence instead, which already removes
them from the maps, so that step is omitted.
"""

from __future__ import annotations

import cv2
import numpy as np

CANVAS = 128
SIGMA = 8.0
FINAL = 64
CUT = 10
EPS = 1e-3
LIMBS = ((0, 1), (0, 2), (1, 3), (2, 4), (0, 5), (5, 7), (7, 9), (0, 6), (6, 8), (8, 10), (5, 11), (11, 13), (13, 15), (6, 12), (12, 14), (14, 16), (11, 12))
LHIP, RHIP = 11, 12


def _centre_and_scale(seq: np.ndarray) -> np.ndarray:
    xy = seq[:, :, :2] - ((seq[:, LHIP, :2] + seq[:, RHIP, :2]) / 2.0)[:, None, :]
    span = xy[:, :, 1].max(axis=1) - xy[:, :, 1].min(axis=1)
    xy = xy * ((CANVAS // 1.5) / np.maximum(span, 1e-6))[:, None, None]
    return xy + CANVAS // 2


def _window(lo: float, hi: float, size: int) -> tuple[int, int]:
    # int() truncates towards zero, as in OpenGait, which matters for points left of the canvas.
    return max(int(lo - 3 * SIGMA), 0), min(int(hi + 3 * SIGMA) + 1, size)


def _joint(arr: np.ndarray, centre: np.ndarray, value: float) -> None:
    if value < EPS:
        return
    sx, ex = _window(centre[0], centre[0], arr.shape[1])
    sy, ey = _window(centre[1], centre[1], arr.shape[0])
    x = np.arange(sx, ex, 1, np.float32)
    y = np.arange(sy, ey, 1, np.float32)
    if not (len(x) and len(y)):
        return
    y = y[:, None]
    patch = np.exp(-((x - centre[0]) ** 2 + (y - centre[1]) ** 2) / 2 / SIGMA**2) * value
    arr[sy:ey, sx:ex] = np.maximum(arr[sy:ey, sx:ex], patch)


def _limb(arr: np.ndarray, a: np.ndarray, b: np.ndarray, va: float, vb: float) -> None:
    value = min(va, vb)
    if value < EPS:
        return
    sx, ex = _window(min(a[0], b[0]), max(a[0], b[0]), arr.shape[1])
    sy, ey = _window(min(a[1], b[1]), max(a[1], b[1]), arr.shape[0])
    x = np.arange(sx, ex, 1, np.float32)
    y = np.arange(sy, ey, 1, np.float32)
    if not (len(x) and len(y)):
        return
    y = y[:, None]
    d2a = (x - a[0]) ** 2 + (y - a[1]) ** 2
    d2b = (x - b[0]) ** 2 + (y - b[1]) ** 2
    d2ab = (a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2
    if d2ab < 1:
        _joint(arr, a, va)
        return
    coeff = (d2a - d2b + d2ab) / 2.0 / d2ab
    a_dom = coeff <= 0
    b_dom = coeff >= 1
    seg = 1 - a_dom - b_dom
    px = x + np.zeros_like(y)
    py = y + np.zeros_like(x)
    projx = a[0] + coeff * (b[0] - a[0])
    projy = a[1] + coeff * (b[1] - a[1])
    d2line = (px - projx) ** 2 + (py - projy) ** 2
    d2 = a_dom * d2a + b_dom * d2b + seg * d2line
    patch = np.exp(-d2 / 2.0 / SIGMA**2) * value
    arr[sy:ey, sx:ex] = np.maximum(arr[sy:ey, sx:ex], patch)


def _grey8(m: np.ndarray) -> np.ndarray:
    """matplotlib's grey colour table at 256 levels, then back to 8 bits, as OpenGait does."""
    idx = np.clip((m.astype(np.float64) * 256).astype(np.int64), 0, 255)
    lut = np.linspace(0.0, 1.0, 256)
    return (lut[idx] * 255).astype(np.uint8).astype(np.float64)


def _align(m: np.ndarray) -> np.ndarray:
    img = m / 255.0
    rows = img.sum(axis=1)
    top = int((rows != 0).argmax())
    bottom = int((rows != 0).cumsum().argmax())
    height = bottom - top + 1
    crop = img[top : bottom + 1, CANVAS // 2 - height // 2 : CANVAS // 2 + height // 2 + 1]
    crop = cv2.resize(crop, (FINAL, FINAL), interpolation=cv2.INTER_AREA)
    return (crop * 255).astype(np.uint8)


def skeleton_maps(keypoints: np.ndarray) -> np.ndarray:
    """``[T, 17, 3]`` keypoints in pixels to uint8 maps ``[T, 2, 64, 64]`` (limbs, joints)."""
    seq = np.asarray(keypoints, np.float32)
    xy = _centre_and_scale(seq)
    conf = seq[:, :, 2]
    out = np.zeros((len(seq), 2, FINAL, FINAL), np.uint8)
    for t in range(len(seq)):
        limb = np.zeros((CANVAS, CANVAS), np.float32)
        for i, j in LIMBS:
            _limb(limb, xy[t, i], xy[t, j], float(conf[t, i]), float(conf[t, j]))
        joint = np.zeros((CANVAS, CANVAS), np.float32)
        for k in range(seq.shape[1]):
            _joint(joint, xy[t, k], float(conf[t, k]))
        out[t, 0] = _align(_grey8(limb))
        out[t, 1] = _align(_grey8(joint))
    return out


def prepare(keypoints: np.ndarray, fps: float = 0.0) -> np.ndarray:
    """Model input ``[1, T, 2, 64, 44]`` in [0, 1] from ``[T, 17, 3]`` keypoints in pixels."""
    maps = skeleton_maps(keypoints)[..., CUT:-CUT].astype(np.float32) / 255.0
    return maps[None]
