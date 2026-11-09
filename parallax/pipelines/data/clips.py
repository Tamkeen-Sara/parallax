"""Reference clips and proxies.

A clip is a reference into a source video, ``(video_id, start_s, end_s)``, with the matching
half-open frame range ``[start_frame, end_frame)``. Stages pass references around and read the
source video directly, read only. Pixels are copied only when a stage truly needs a file of its
own, such as a proxy for a labeller in CVAT, and then ``materialise`` writes a proxy into the work
area, never next to the source. The campus disk is full and the footage folder is read only, so
this is the default for every data pipeline stage.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import cv2

from parallax.core.footage import FootageGuard
from parallax.pipelines.data.common import write_json
from parallax.pipelines.data.video import iter_frames

PROXY_DIR = "proxies"


@dataclass(frozen=True)
class ClipRef:
    video_id: str
    start_s: float
    end_s: float

    @classmethod
    def from_clip(cls, clip: dict[str, Any]) -> "ClipRef":
        return cls(clip["video_id"], float(clip["start_s"]), float(clip["end_s"]))


def proxy_path(clip: dict[str, Any], work_dir: str | Path) -> Path:
    return Path(work_dir) / PROXY_DIR / f"{clip['clip_id']}.mp4"


def materialise(clip: dict[str, Any], work_dir: str | Path, source_path: str | Path,
                max_width: Optional[int] = None, guard: Optional[FootageGuard] = None) -> Path:
    """Write the clip's frames to a proxy file in the work area and return its path.

    The source is read sequentially from its first frame, which is exact for every codec, and
    opened for reading only. The proxy is written under ``<work_dir>/proxies``. A proxy that
    already exists is reused. ``max_width`` downscales wide footage to save disk. The guard
    refuses a work area inside a footage root, which would otherwise put a file next to the
    original footage.
    """
    guard = guard or FootageGuard.for_roots([Path(source_path).parent])
    dst = proxy_path(clip, guard.check_output(work_dir))
    if dst.exists() and dst.stat().st_size > 0:
        return dst
    dst.parent.mkdir(parents=True, exist_ok=True)
    start, end = int(clip["start_frame"]), int(clip["end_frame"])
    fps = float(clip.get("fps") or 25.0)
    writer = None
    try:
        for idx, _ts, frame in iter_frames(source_path):
            if idx >= end:
                break
            if idx < start:
                continue
            if max_width and frame.shape[1] > max_width:
                h = int(round(frame.shape[0] * max_width / frame.shape[1]))
                frame = cv2.resize(frame, (max_width, h), interpolation=cv2.INTER_AREA)
            if writer is None:
                writer = cv2.VideoWriter(str(dst), cv2.VideoWriter_fourcc(*"mp4v"), fps, (frame.shape[1], frame.shape[0]))
            writer.write(frame)
    finally:
        if writer is not None:
            writer.release()
    write_json(dst.with_suffix(".proxy.json"), {
        "clip_id": clip["clip_id"], "video_id": clip["video_id"], "start_s": clip.get("start_s"),
        "end_s": clip.get("end_s"), "start_frame": start, "end_frame": end, "max_width": max_width,
        "note": "Proxy written to the work area. The source video is unchanged and remains the reference.",
    })
    return dst
