"""The pre-screen (plan Task 2.1): how busy each video is, minute by minute, without touching it.

It reads the footage index and, for every readable video, decodes only keyframes (the reference
frames recorders write every few seconds) with PyAV, opened read only. Two signals come out per
time bucket:

* motion: the share of a tiny grey copy of the frame that changed since the previous keyframe;
* persons: how many people a detector finds on a sparser sample of those keyframes. Motion alone
  prunes little on corridor cameras, where people stand still, so a person detector runs too:
  RF-DETR on the GPU workstation, or the motion detector as a CPU fallback.

Each video gets a JSON time series in ``<out>/prescreen/<video_id>.json`` and an activity score.
Nothing is written but numbers: no frame, crop or thumbnail ever reaches the disk. The run is
resumable: a video whose result already exists for the same file and settings is skipped. The
output folder must lie outside the footage root, and the tree is snapshotted before and after.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Callable, Iterator, Optional

import cv2
import numpy as np

from parallax.core.footage import FootageGuard, compare_snapshots, snapshot_tree
from parallax.pipelines.data.common import DataPipelineError, content_hash, write_json
from parallax.pipelines.data.footage_index import read_index

SMALL = (64, 36)
PIXEL_CHANGE = 18
DEFAULTS = {"bucket_seconds": 60.0, "detector": "motion", "detect_every_s": 10.0, "max_keyframe_gap_s": 0.0}


def keyframes(path: Path, every_s: float = 0.0) -> Iterator[tuple[float, np.ndarray]]:
    """Yield (seconds from the start, BGR image) for keyframes, read only with PyAV.

    Falls back to OpenCV, reading one frame every ``every_s`` seconds, when PyAV is missing or
    the file has fewer than two keyframes.
    """
    got = 0
    try:
        import av

        with av.open(str(path), mode="r") as container:
            stream = container.streams.video[0]
            stream.codec_context.skip_frame = "NONKEY"
            tb = float(stream.time_base)
            origin = (stream.start_time or 0) * tb
            for frame in container.decode(stream):
                if frame.pts is None:
                    continue
                got += 1
                yield frame.pts * tb - origin, frame.to_ndarray(format="bgr24")
    except ImportError:
        pass
    except Exception:  # A damaged file: keep what was read, then try the fallback.
        pass
    if got >= 2:
        return
    cap = cv2.VideoCapture(str(path))
    try:
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        step = max(1, int(round(fps * (every_s or 2.0))))
        i = 0
        while True:
            ok = cap.grab()
            if not ok:
                break
            if i % step == 0:
                ok, img = cap.retrieve()
                if ok:
                    yield i / fps, img
            i += 1
    finally:
        cap.release()


def make_person_counter(name: str) -> Callable[[str, int, float, np.ndarray], int]:
    """A function (camera, index, seconds, image) to a person count, from the shared detectors."""
    if name == "none":
        return lambda cam, i, t, img: 0
    from parallax.perception.detectors import build_detector
    from parallax.perception.video import Frame

    det = build_detector(name)

    def count(cam: str, i: int, t: float, img: np.ndarray) -> int:
        return len(det.detect(Frame(cam, i, t, img, 1.0)))

    return count


def screen_video(path: Path, camera: str, settings: dict[str, Any], counter: Callable[..., int]) -> dict[str, Any]:
    bucket = float(settings["bucket_seconds"])
    detect_every = float(settings["detect_every_s"])
    buckets: dict[int, dict[str, float]] = {}
    prev = None
    last_detect = -1e9
    n = 0
    t0 = time.perf_counter()
    for t, img in keyframes(path):
        n += 1
        small = cv2.cvtColor(cv2.resize(img, SMALL, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY).astype(np.int16)
        b = buckets.setdefault(int(t // bucket), {"motion_sum": 0.0, "motion_n": 0, "motion_max": 0.0, "persons_max": 0, "detected": 0})
        if prev is not None:
            change = float((np.abs(small - prev) > PIXEL_CHANGE).mean())
            b["motion_sum"] += change
            b["motion_n"] += 1
            b["motion_max"] = max(b["motion_max"], change)
        prev = small
        if t - last_detect >= detect_every:
            b["persons_max"] = max(b["persons_max"], counter(camera, n, t, img))
            b["detected"] += 1
            last_detect = t
    series = []
    for k in sorted(buckets):
        b = buckets[k]
        motion = b["motion_sum"] / b["motion_n"] if b["motion_n"] else 0.0
        series.append({"t_s": k * bucket, "motion": round(motion, 4), "motion_max": round(b["motion_max"], 4),
                       "persons": int(b["persons_max"]), "detected": bool(b["detected"])})
    active = [s for s in series if s["motion"] > 0.01 or s["persons"] > 0]
    score = float(np.mean([min(1.0, s["motion"] * 10) * 0.5 + min(1.0, s["persons"] / 3) * 0.5 for s in series])) if series else 0.0
    return {"keyframes": n, "seconds": round(time.perf_counter() - t0, 2), "series": series,
            "activity_score": round(score, 4), "active_share": round(len(active) / len(series), 4) if series else 0.0,
            "persons_max": max((s["persons"] for s in series), default=0)}


def run_prescreen(index_dir: str | Path, footage_root: str | Path, out_dir: str | Path,
                  settings: Optional[dict[str, Any]] = None, max_videos: Optional[int] = None,
                  counter: Optional[Callable[..., int]] = None, ctx: Any = None) -> dict[str, Any]:
    """Screen every readable video in the index. Returns counts and the integrity report.

    ``max_videos`` stops after that many new videos, which is how a long run is split, and how the
    tests interrupt one.
    """
    root = Path(footage_root)
    guard = FootageGuard.for_roots([root])
    out = guard.check_output(out_dir)
    cfg = {**DEFAULTS, **(settings or {})}
    rows = [r for r in read_index(index_dir) if r["status"] == "ok"]
    if not rows:
        raise DataPipelineError(f"the index in {index_dir} has no readable videos; run parallax data index first")
    counter = counter or make_person_counter(cfg["detector"])
    settings_hash = content_hash(cfg)[:12]
    before = snapshot_tree(root)
    done = skipped = 0
    for r in rows:
        dest = out / "prescreen" / f"{r['video_id']}.json"
        key = {"rel_path": r["rel_path"], "size": r["size_bytes"], "settings": settings_hash}
        if dest.exists():
            try:
                if json.loads(dest.read_text(encoding="utf-8")).get("key") == key:
                    skipped += 1
                    continue
            except json.JSONDecodeError:
                pass
        if max_videos is not None and done >= max_videos:
            break
        res = screen_video(root / r["rel_path"], r["camera_code"], cfg, counter)
        start = r.get("corrected_start_time") or r.get("start_time")
        write_json(dest, {"key": key, "video_id": r["video_id"], "camera_code": r["camera_code"], "start_time": start,
                          "time_status": r["time_status"], "settings": cfg, **res})
        done += 1
        if ctx is not None:
            ctx.log.append("footage.prescreen_video", "data_pipeline", {"video_id": r["video_id"], "camera": r["camera_code"],
                                                                       "activity_score": res["activity_score"]})
    integrity = compare_snapshots(before, snapshot_tree(root))
    summary = summarise_prescreen(out)
    summary.update({"screened_now": done, "skipped_finished": skipped, "remaining": len(rows) - done - skipped,
                    "integrity": integrity.to_dict(), "settings": cfg})
    write_json(out / "prescreen_summary.json", summary)
    if ctx is not None:
        ctx.log.append("footage.prescreen", "data_pipeline", {k: summary[k] for k in ("screened_now", "skipped_finished", "remaining")}
                       | {"integrity_unchanged": integrity.unchanged})
    return summary


def summarise_prescreen(out_dir: str | Path) -> dict[str, Any]:
    """Per camera and hour of day: mean motion, the most people seen, and videos screened."""
    import datetime as dt

    per: dict[str, dict[str, dict[str, float]]] = {}
    videos = 0
    for p in sorted((Path(out_dir) / "prescreen").glob("*.json")):
        d = json.loads(p.read_text(encoding="utf-8"))
        videos += 1
        start = dt.datetime.fromisoformat(d["start_time"]) if d.get("start_time") and d.get("time_status") == "resolved" else None
        for s in d["series"]:
            hour = "unresolved" if start is None else str((start + dt.timedelta(seconds=s["t_s"])).hour)
            c = per.setdefault(d["camera_code"], {}).setdefault(hour, {"buckets": 0, "motion_sum": 0.0, "persons_max": 0})
            c["buckets"] += 1
            c["motion_sum"] += s["motion"]
            c["persons_max"] = max(c["persons_max"], s["persons"])
    table = {cam: {h: {"buckets": v["buckets"], "motion_mean": round(v["motion_sum"] / v["buckets"], 4), "persons_max": v["persons_max"]}
                   for h, v in sorted(hours.items())} for cam, hours in sorted(per.items())}
    return {"videos_screened": videos, "per_camera_hour": table}
