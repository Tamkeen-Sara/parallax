"""Add the face channel to an existing perception cache without running perception again.

The campus_gpu cache was built with detection, tracking, pose and appearance but without the face
channel, so Module 2 never saw a face. This script reads the cache, decodes the same frames from
the local recordings the live wall plays, matches each one to its cached frame exactly as the live
path does (``PerceptionCache.get`` with the drift tolerant frame number match), runs the face
channel (YuNet and SFace) on the cached person boxes at the channel's own cadence, and writes a new
cache with the face records in the format ``build_cache`` writes. The original cache is never
changed, since the live server reads it.

Each camera is done in its own thread and its result is saved in the work folder as soon as it is
finished, so a rerun skips the cameras that are already done.

    python scripts/campus/face_augment.py --site configs/sites/campus_gpu.yaml \
        --cache runs/perception_cache/campus_gpu/cache.pkl --out runs/perception_cache/campus_gpu/cache_face.pkl \
        --cameras cr01 cr03 cr05 ug01 --work work/face_augment
"""

from __future__ import annotations

import argparse
import pickle
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from parallax.core.config import load_settings  # noqa: E402
from parallax.core.eventlog import EventLog  # noqa: E402
from parallax.perception.cache import PerceptionCache  # noqa: E402
from parallax.perception.channels import SFACE, YUNET, FaceChannel, fetch, run_channels  # noqa: E402

PRINT_LOCK = threading.Lock()


def say(msg: str) -> None:
    with PRINT_LOCK:
        print(time.strftime("%H:%M:%S"), msg, flush=True)


def camera_faces(settings, cache: PerceptionCache, camera_id: str, models_dir: Path, every_s: float, min_face_px: int,
                 max_frames: int = 0) -> dict[int, dict[str, Any]]:
    """Face records of every cached frame of one camera that the live path would serve, keyed by
    the identity of the cached frame object so they can be attached afterwards."""
    from parallax.pipelines.annotation.auto import _make_feed

    channel = FaceChannel(fetch(YUNET, models_dir), fetch(SFACE, models_dir), every_s=every_s, min_face_px=min_face_px)
    window = settings.live.window_s
    fps = settings.perception.sample_fps
    last_look: dict[tuple[str, str, int], float] = {}
    out: dict[int, dict[str, Any]] = {}
    done: set[int] = set()
    n = hits = faces = 0
    t0 = time.time()
    for cam in [c for c in settings.cameras if c.camera_id == camera_id]:
        try:
            feed = _make_feed(cam, fps, (window[0], window[1])) if window and len(window) == 2 else None
        except RuntimeError as e:
            say(f"{camera_id}: skipped {Path(cam.source).name}: {e}")
            continue
        if feed is None:
            from parallax.perception.video import Feed

            feed = Feed(cam, fps)
        while True:
            fr = feed.read()
            if fr is None:
                break
            n += 1
            f = cache.get(camera_id, fr.recorded_ts, fr.frame_idx)
            if f is None or id(f) in done:
                continue
            done.add(id(f))
            hits += 1
            persons = f.get("persons") or []
            if not persons:
                continue
            boxes = [p["bbox"] if isinstance(p["bbox"], list) else [p["bbox"]["x1"], p["bbox"]["y1"], p["bbox"]["x2"], p["bbox"]["y2"]] for p in persons]
            tids = [int(p["local_track_id"]) for p in persons]
            rec = run_channels([channel], camera_id, float(f["ts"]), tids, boxes, fr.image, last_look)
            if rec:
                out[id(f)] = rec
                faces += len(rec["face"]["rows"])
            if hits % 500 == 0:
                say(f"{camera_id}: {hits} cached frames matched of {n} read, {faces} faces, {time.time() - t0:.0f} s")
            if max_frames and hits >= max_frames:
                break
        feed.close()
        if max_frames and hits >= max_frames:
            break
    say(f"{camera_id}: finished, {hits} cached frames matched of {n} read, {faces} faces, {len(out)} frames with a face, {time.time() - t0:.0f} s")
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--site", required=True)
    ap.add_argument("--cache", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--cameras", nargs="+", required=True)
    ap.add_argument("--work", default="work/face_augment")
    ap.add_argument("--models", default="models/channels")
    ap.add_argument("--every-s", type=float, default=1.0)
    ap.add_argument("--min-face-px", type=int, default=20)
    args = ap.parse_args()

    settings = load_settings(args.site)
    if Path(args.out).resolve() == Path(args.cache).resolve():
        raise SystemExit("The output must be a new file: the live server reads the original cache.")
    log = EventLog(settings.store.eventlog_path)
    work = Path(args.work)
    work.mkdir(parents=True, exist_ok=True)
    say(f"loading {args.cache}")
    cache = PerceptionCache(args.cache)
    # Cached frames are matched to per-camera position in a stable order, so a saved camera result
    # can be attached again after a restart, when object identities have changed.
    order: dict[str, list[dict[str, Any]]] = {}
    for s in cache.sessions:
        for f in s:
            order.setdefault(f["camera_id"], []).append(f)
    log.append("face_augment_start", "perception", {"site_id": settings.site, "cache": args.cache, "out": args.out, "cameras": args.cameras,
                                                     "every_s": args.every_s, "min_face_px": args.min_face_px})

    def run(cam: str) -> str:
        saved = work / f"{cam}.pkl"
        if saved.exists():
            say(f"{cam}: already done, loading {saved}")
            return cam
        res = camera_faces(settings, cache, cam, Path(args.models), args.every_s, args.min_face_px)
        pos = {id(f): i for i, f in enumerate(order.get(cam, []))}
        with open(saved.with_suffix(".tmp"), "wb") as fh:
            pickle.dump({pos[k]: v for k, v in res.items()}, fh)
        saved.with_suffix(".tmp").replace(saved)
        return cam

    with ThreadPoolExecutor(max_workers=len(args.cameras)) as pool:
        list(pool.map(run, args.cameras))

    channel_meta = None
    stats: dict[str, dict[str, int]] = {}
    for cam in args.cameras:
        with open(work / f"{cam}.pkl", "rb") as fh:
            recs = pickle.load(fh)
        frames = order.get(cam, [])
        for i, rec in recs.items():
            frames[i]["channels"] = {**(frames[i].get("channels") or {}), **rec}
        stats[cam] = {"cached_frames": len(frames), "frames_with_face": len(recs), "faces": sum(len(r["face"]["rows"]) for r in recs.values())}
    channel_meta = {"face": {"model": f"yunet:{Path(YUNET).name}+sface:{Path(SFACE).name}", "every_s": args.every_s,
                             "min_face_px": args.min_face_px, "added_by": "scripts/campus/face_augment.py", "cameras": args.cameras}}
    meta = {**cache.meta, "channels": {**(cache.meta.get("channels") or {}), **channel_meta}, "face_augment": stats}
    out = Path(args.out)
    tmp = out.with_suffix(".tmp")
    say(f"writing {out}")
    with open(tmp, "wb") as fh:
        pickle.dump({"meta": meta, "sessions": cache.sessions}, fh)
    tmp.replace(out)
    log.append("face_augment_done", "perception", {"site_id": settings.site, "out": str(out), "stats": stats})
    say(f"done: {stats}")


if __name__ == "__main__":
    main()
