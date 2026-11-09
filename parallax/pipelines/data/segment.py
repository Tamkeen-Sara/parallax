"""Stage 5: segment admitted videos into fixed-length reference clips.

A clip is a reference into its source video: ``(video_id, start_s, end_s)`` together with the
half-open frame range ``[start_frame, end_frame)``. That definition is what the split and
annotation stages use and what the release id hashes. Segmenting writes this list, a manifest,
and no video files: the campus disk is full and the footage folder is read only, so stages read
the source directly and ``parallax.pipelines.data.clips.materialise`` writes a proxy into the work
area only when a stage needs a file of its own.

Setting ``segment.write_proxies: true`` also writes one file per clip into the work area for
labellers, with ffmpeg (re-encoded with bit-exact flags so frame ranges are accurate) or, when
ffmpeg is unavailable or fails, with OpenCV. Encoded bytes can differ between ffmpeg builds, so
clip file hashes are recorded in the datasheet but are deliberately not part of the release id.
"""

from __future__ import annotations

import datetime as dt
import shutil
import subprocess
from pathlib import Path
from typing import Any

import cv2

from parallax.pipelines.data.common import sha256_file
from parallax.pipelines.data.video import iter_frames


def plan_clips(n_frames: int, fps: float, clip_seconds: float, min_clip_seconds: float) -> list[tuple[int, int]]:
    """Cut ``n_frames`` into ranges of ``clip_seconds``. A short tail joins the previous clip."""
    if n_frames <= 0 or fps <= 0:
        return []
    size = max(1, int(round(clip_seconds * fps)))
    min_size = max(1, int(round(min_clip_seconds * fps)))
    ranges = [(s, min(s + size, n_frames)) for s in range(0, n_frames, size)]
    if len(ranges) > 1 and ranges[-1][1] - ranges[-1][0] < min_size:
        last = ranges.pop()
        ranges[-1] = (ranges[-1][0], last[1])
    return ranges


def _ffmpeg_cut(src: str, dst: Path, start: int, end: int, fps: float) -> bool:
    exe = shutil.which("ffmpeg")
    if not exe:
        return False
    cmd = [
        exe, "-y", "-v", "error", "-ss", f"{start / fps:.6f}", "-i", src, "-frames:v", str(end - start),
        "-an", "-map_metadata", "-1", "-c:v", "libx264", "-preset", "veryfast", "-crf", "18", "-threads", "1",
        "-pix_fmt", "yuv420p", "-fflags", "+bitexact", "-flags:v", "+bitexact", str(dst),
    ]
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
    except (OSError, subprocess.SubprocessError):
        return False
    return r.returncode == 0 and dst.exists() and dst.stat().st_size > 0


def _opencv_cut_all(src: str, ranges: list[tuple[int, int]], dsts: list[Path], fps: float) -> None:
    """Write every clip of one source in a single sequential pass."""
    writers: dict[int, cv2.VideoWriter] = {}
    k = 0
    try:
        for idx, _ts, frame in iter_frames(src):
            while k < len(ranges) and idx >= ranges[k][1]:
                if k in writers:
                    writers.pop(k).release()
                k += 1
            if k >= len(ranges):
                break
            if idx >= ranges[k][0]:
                if k not in writers:
                    h, w = frame.shape[:2]
                    dsts[k].parent.mkdir(parents=True, exist_ok=True)
                    writers[k] = cv2.VideoWriter(str(dsts[k]), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
                writers[k].write(frame)
    finally:
        for w in writers.values():
            w.release()


def run_segment(manifest, work: Path, ingest: dict[str, Any], gate: dict[str, Any], quality: dict[str, Any] | None) -> dict[str, Any]:
    cfg = manifest.stage_settings("segment")
    backend = cfg.get("backend", "auto")
    write_proxies = bool(cfg.get("write_proxies", False))
    admitted = set(gate["admitted"])
    clips: list[dict[str, Any]] = []
    for v in ingest["videos"]:
        vid = v.get("video_id")
        if vid not in admitted:
            continue
        fps = float((v.get("probe") or {}).get("fps") or 25.0)
        q = (quality or {}).get("videos", {}).get(vid, {})
        n = int(q.get("decoded_frames") or (v.get("probe") or {}).get("frame_count_header") or 0)
        ranges = plan_clips(n, fps, float(cfg.get("clip_seconds", 10.0)), float(cfg.get("min_clip_seconds", 1.0)))
        dsts = [work / "clips" / f"{vid}_c{i:04d}.mp4" for i in range(len(ranges))]
        used = ["reference"] * len(ranges)
        if write_proxies:
            need_cv = []
            for i, (s, e) in enumerate(ranges):
                ok = backend in ("auto", "ffmpeg") and _ffmpeg_cut(v["path"], dsts[i], s, e, fps)
                if not ok and backend == "ffmpeg":
                    raise RuntimeError(f"ffmpeg failed to cut {vid} frames {s} to {e}; install ffmpeg or set segment.backend: opencv")
                used[i] = "ffmpeg" if ok else "opencv"
                if not ok:
                    need_cv.append(i)
            if need_cv:
                _opencv_cut_all(v["path"], [ranges[i] for i in need_cv], [dsts[i] for i in need_cv], fps)
        start = dt.datetime.fromisoformat(v["start_time"]) if v.get("start_time") else None
        for i, (s, e) in enumerate(ranges):
            clip_start = start + dt.timedelta(seconds=s / fps) if start else None
            day = clip_start.astimezone(manifest.timezone).date().isoformat() if clip_start else "unknown"
            clips.append(
                {
                    "clip_id": f"{vid}_c{i:04d}",
                    "video_id": vid,
                    "source_sha256": v["sha256"],
                    "site": v["site"],
                    "camera_id": v["camera_id"],
                    "start_frame": s,
                    "end_frame": e,
                    "start_s": round(s / fps, 6),
                    "end_s": round(e / fps, 6),
                    "fps": fps,
                    "start_time": clip_start.isoformat() if clip_start else None,
                    "day": day,
                    "file": str(dsts[i].relative_to(work)) if write_proxies else None,
                    "file_sha256": sha256_file(dsts[i]) if write_proxies and dsts[i].exists() else None,
                    "writer": used[i],
                }
            )
    clips.sort(key=lambda c: c["clip_id"])
    return {"settings": cfg, "clips": clips, "count": len(clips)}
