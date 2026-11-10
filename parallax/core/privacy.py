"""Face blurring for anything a person looks at in the interface.

Parallax never recognises faces, and the interface hides them by default. Without a face
detector (which would itself be a face model), the head is located from what perception already
knows: COCO keypoints 0 to 4 (nose, eyes, ears) when pose is available, otherwise the top part
of each person box, where the head is in an upright person. The region is pixelated and then
blurred, so no detail survives at any zoom. The rule errs on the side of hiding too much.
"""

from __future__ import annotations

from typing import Iterable, Optional, Sequence

import cv2
import numpy as np

HEAD_SHARE = 0.24  # share of an upright person box, from the top, that holds the head
FACE_KEYPOINTS = (0, 1, 2, 3, 4)


def _obscure(img: np.ndarray, x1: int, y1: int, x2: int, y2: int) -> None:
    h, w = img.shape[:2]
    x1, y1, x2, y2 = max(0, x1), max(0, y1), min(w, x2), min(h, y2)
    if x2 - x1 < 2 or y2 - y1 < 2:
        return
    roi = img[y1:y2, x1:x2]
    small = cv2.resize(roi, (max(1, (x2 - x1) // 12), max(1, (y2 - y1) // 12)), interpolation=cv2.INTER_AREA)
    roi[:] = cv2.GaussianBlur(cv2.resize(small, (x2 - x1, y2 - y1), interpolation=cv2.INTER_NEAREST), (0, 0), 3)


def head_box(box: Sequence[float], keypoints: Optional[Sequence[Sequence[float]]] = None, min_conf: float = 0.3) -> tuple[int, int, int, int]:
    """The region to hide for one person: around the face keypoints, or the top of the box."""
    x1, y1, x2, y2 = (float(v) for v in box)
    if keypoints is not None and len(keypoints) >= 5:
        pts = [(k[0], k[1]) for i, k in enumerate(keypoints) if i in FACE_KEYPOINTS and len(k) > 2 and k[2] >= min_conf]
        if len(pts) >= 2:
            xs, ys = [p[0] for p in pts], [p[1] for p in pts]
            pad = max(8.0, 0.6 * (max(xs) - min(xs) + max(ys) - min(ys)))
            return int(min(xs) - pad), int(min(ys) - pad * 1.2), int(max(xs) + pad), int(max(ys) + pad)
    return int(x1), int(y1), int(x2), int(y1 + HEAD_SHARE * (y2 - y1))


def blur_heads(img: np.ndarray, boxes: Optional[Iterable[Sequence[float]]] = None,
               keypoints: Optional[Iterable[Optional[Sequence[Sequence[float]]]]] = None) -> np.ndarray:
    """A copy of ``img`` with every head hidden. With no boxes the image is one person crop."""
    out = img.copy()
    boxes = list(boxes) if boxes is not None else [(0, 0, img.shape[1], img.shape[0])]
    kps = list(keypoints) if keypoints is not None else [None] * len(boxes)
    for box, kp in zip(boxes, kps):
        _obscure(out, *head_box(box, kp))
    return out
