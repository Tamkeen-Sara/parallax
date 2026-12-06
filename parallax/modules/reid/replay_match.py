"""Recognise footage that the system has already processed.

A camera shows exactly one picture at a given recorder time. If a new tracklet on a camera has its
boxes in the same places, at the same times, as a tracklet already stored for that camera, it is the
same observation seen a second time (the recording was played again), not a second person. Two
different people cannot stand in the same box on the same camera at the same moment.

This is different from a real conflict, which the gallery's feasibility check rules out: one person
seen on two cameras that do not overlap at the same time, or two different boxes on one camera.
"""

from __future__ import annotations

from typing import Optional, Sequence

import numpy as np


def box_iou(a: Sequence[float], b: Sequence[float]) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def matched_frames(
    ts_new: Sequence[float],
    boxes_new: Sequence[Sequence[float]],
    ts_old: Sequence[float],
    boxes_old: Sequence[Sequence[float]],
    tol: float,
    min_iou: float = 0.5,
    min_frames: int = 3,
    min_share: float = 0.6,
) -> int:
    """How many frames of the new tracklet repeat the old one, or 0 if it is not a repeat.

    Only the new frames that fall inside the old tracklet's time span are compared; each is paired
    with the old frame nearest in time (within ``tol`` seconds). The new tracklet is a repeat when at
    least ``min_frames`` pairs overlap by ``min_iou`` and they are at least ``min_share`` of the
    comparable frames.
    """
    if not ts_new or not ts_old:
        return 0
    old_t = np.asarray(ts_old, dtype=np.float64)
    order = np.argsort(old_t)
    old_t = old_t[order]
    lo, hi = old_t[0] - tol, old_t[-1] + tol
    compared = hits = 0
    for t, box in zip(ts_new, boxes_new):
        if t < lo or t > hi:
            continue
        compared += 1
        j = int(np.searchsorted(old_t, t))
        best = None
        for k in (j - 1, j):
            if 0 <= k < len(old_t) and abs(old_t[k] - t) <= tol and (best is None or abs(old_t[k] - t) < abs(old_t[best] - t)):
                best = k
        if best is not None and box_iou(box, boxes_old[int(order[best])]) >= min_iou:
            hits += 1
    if hits >= min_frames and hits >= min_share * compared:
        return hits
    return 0


def best_repeat(
    ts_new: Sequence[float], boxes_new: Sequence[Sequence[float]], stored: list[dict], tol: float
) -> Optional[tuple[str, int]]:
    """(tracklet id, matched frames) of the stored tracklet that the new one repeats, if any.

    ``stored`` holds ``track_boxes`` documents (``tracklet_id``, ``ts``, ``boxes``) of the same camera.
    """
    best: Optional[tuple[str, int]] = None
    for doc in stored:
        n = matched_frames(ts_new, boxes_new, doc.get("ts") or [], doc.get("boxes") or [], tol)
        if n and (best is None or n > best[1]):
            best = (doc["tracklet_id"], n)
    return best
