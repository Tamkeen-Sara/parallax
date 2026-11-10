"""Keypoint shift check: are this site's pose keypoints like the ones the gait model learned on?

A learned gait model is trained on keypoints from one pose estimator (SkeletonGait's published
GREW checkpoint used HRNet). Parallax runs RTMPose. Two estimators place the same joints a little
differently and give different confidence values, and a model can be sensitive to that. This
module turns a keypoint sequence into a handful of body proportion and confidence features that
do not depend on image size, and compares their distribution on site data with a reference
distribution stored in the bundle (``keypoint_stats.json``).

The shift of a feature is the difference of the means divided by the reference standard
deviation, so 0.5 means "the site average sits half a reference spread away". A report with
several features above ``FLAG`` says the model is being fed data unlike its training data, which
is a reason to expect weaker gait scores before any identity is mislabelled.
"""

from __future__ import annotations

from typing import Any

import numpy as np

LSH, RSH, LEL, REL, LWR, RWR, LHIP, RHIP, LKNE, RKNE, LANK, RANK = 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16
FEATURES = (
    "shoulder_width", "torso", "thigh", "shin", "upper_arm", "forearm", "hip_width",
    "ankle_spread", "mean_confidence", "lower_body_confidence",
)
FLAG = 0.5


def _d(seq: np.ndarray, a: int, b: int) -> np.ndarray:
    return np.linalg.norm(seq[:, a, :2] - seq[:, b, :2], axis=1)


def keypoint_features(seq: np.ndarray) -> np.ndarray:
    """Per frame features, shape ``[T, len(FEATURES)]``, from keypoints ``[T, 17, 3]`` in pixels.

    Lengths are divided by the frame's body height (head to ankle) so they do not depend on how
    far the person is from the camera. Frames with no measurable height are dropped.
    """
    seq = np.asarray(seq, np.float32)
    height = (seq[:, LANK, 1] + seq[:, RANK, 1]) / 2 - seq[:, 0, 1]
    ok = height > 1.0
    s, h = seq[ok], height[ok]
    if len(s) == 0:
        return np.zeros((0, len(FEATURES)), np.float32)
    sh = (s[:, LSH, :2] + s[:, RSH, :2]) / 2
    hip = (s[:, LHIP, :2] + s[:, RHIP, :2]) / 2
    feats = [
        _d(s, LSH, RSH) / h,
        np.linalg.norm(sh - hip, axis=1) / h,
        (_d(s, LHIP, LKNE) + _d(s, RHIP, RKNE)) / 2 / h,
        (_d(s, LKNE, LANK) + _d(s, RKNE, RANK)) / 2 / h,
        (_d(s, LSH, LEL) + _d(s, RSH, REL)) / 2 / h,
        (_d(s, LEL, LWR) + _d(s, REL, RWR)) / 2 / h,
        _d(s, LHIP, RHIP) / h,
        np.abs(s[:, LANK, 0] - s[:, RANK, 0]) / h,
        s[:, :, 2].mean(axis=1),
        s[:, [LHIP, RHIP, LKNE, RKNE, LANK, RANK], 2].mean(axis=1),
    ]
    return np.stack(feats, axis=1).astype(np.float32)


def reference_stats(sequences: list[np.ndarray], source: str) -> dict[str, Any]:
    """Mean and standard deviation of each feature over training sequences, to ship in a bundle."""
    f = np.concatenate([keypoint_features(s) for s in sequences if len(s)])
    return {
        "source": source,
        "features": list(FEATURES),
        "mean": f.mean(axis=0).round(5).tolist(),
        "std": np.maximum(f.std(axis=0), 1e-4).round(5).tolist(),
        "frames": int(len(f)),
    }


def shift_report(reference: dict[str, Any], sequences: list[np.ndarray]) -> dict[str, Any]:
    """Standardised shift of each feature between site sequences and the reference stats."""
    f = np.concatenate([keypoint_features(s) for s in sequences if len(s)])
    if len(f) == 0:
        return {"frames": 0, "flagged": [], "shift": {}}
    shift = (f.mean(axis=0) - np.asarray(reference["mean"])) / np.asarray(reference["std"])
    named = {n: round(float(v), 3) for n, v in zip(FEATURES, shift)}
    return {
        "reference": reference.get("source"),
        "frames": int(len(f)),
        "shift": named,
        "max_abs_shift": round(float(np.abs(shift).max()), 3),
        "flagged": [n for n, v in named.items() if abs(v) > FLAG],
    }
