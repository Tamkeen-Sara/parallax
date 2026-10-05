"""Video probing and sequential frame reading with OpenCV.

Frames are always read sequentially from the first frame. Seeking with
``CAP_PROP_POS_FRAMES`` is inexact for some codecs, and the pipeline needs every stage to see
exactly the same frames on every run so that the release id stays stable.
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterator

import cv2
import numpy as np


def probe(path: str | Path) -> dict:
    """Container-level metadata. ``frame_count`` comes from the header and may be approximate."""
    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened():
            return {"readable": False}
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        ok, _ = cap.read()
        return {
            "readable": bool(ok),
            "fps": round(fps, 4) if fps > 0 else None,
            "frame_count_header": n,
            "width": w,
            "height": h,
            "duration_s": round(n / fps, 3) if fps > 0 else None,
        }
    finally:
        cap.release()


def iter_frames(path: str | Path) -> Iterator[tuple[int, float, np.ndarray]]:
    """Yield ``(frame_index, timestamp_ms, frame_bgr)`` for every decodable frame."""
    cap = cv2.VideoCapture(str(path))
    try:
        idx = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            ts = float(cap.get(cv2.CAP_PROP_POS_MSEC) or 0.0)
            yield idx, ts, frame
            idx += 1
    finally:
        cap.release()
