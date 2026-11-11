"""Build a perception cache for one time window of a site's recordings.

``parallax.perception.cache.build_cache`` always runs over whole recordings. A recording of
thirty five minutes is far too long on a CPU when only ten minutes are wanted, so this script does
the same work for a window: real detection, tracking, pose and the promoted appearance model, once,
stored frame by frame. The live pipeline replays it in real time (set ``perception.cache`` in the
site file) and ``parallax annotate auto`` reads it instead of repeating the slow part.

Nothing leaves this machine. The recordings are opened for reading only, and the cache is written
to the path given, which must not be inside a footage folder.

    python scripts/build_window_cache.py --site configs/sites/campus_real.yaml \
        --start-s 0 --end-s 600 --out runs/perception_cache/campus_real/cache.pkl
"""

from __future__ import annotations

import argparse
import datetime as dt
import pickle
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from parallax.core.config import load_settings  # noqa: E402
from parallax.core.context import Context  # noqa: E402
from parallax.core.footage import FootageGuard  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--site", required=True)
    ap.add_argument("--start-s", type=float, default=0.0)
    ap.add_argument("--end-s", type=float, default=600.0)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--log-every", type=int, default=30)
    args = ap.parse_args()

    from parallax.modules.reid.embedders import build_embedder
    from parallax.modules.reid.module import crop
    from parallax.perception.cache import _local_utc_offset_s
    from parallax.perception.pipeline import Perception
    from parallax.perception.video import merged_feeds
    from parallax.pipelines.annotation.auto import _make_feed

    settings = load_settings(args.site)
    FootageGuard.for_roots([Path(c.source).parent for c in settings.cameras]).check_output(args.out.parent)
    ctx = Context.from_settings(settings)
    appearance_dir = ctx.bundle_dir("reid", "appearance")
    if appearance_dir is None:
        raise SystemExit("No appearance bundle is promoted, so there is no real embedder to use. Promote one first.")
    embedder = build_embedder("bundle", appearance_dir)
    perception = Perception(settings.perception)

    by_day: dict[str, list] = {}
    for cam in settings.cameras:
        feed = _make_feed(cam, settings.perception.sample_fps, (args.start_s, args.end_s))
        by_day.setdefault(dt.datetime.fromtimestamp(feed.start_ts).strftime("%Y-%m-%d"), []).append(feed)

    sessions, n, t0 = [], 0, time.time()
    for day in sorted(by_day):
        frames = []
        feeds = by_day[day]
        for fr in merged_feeds(feeds):
            res = perception(fr)
            embs = embedder.embed([crop(fr.image, o.bbox.as_list()) for o in res.persons]) if res.persons else np.zeros((0, 1), np.float32)
            frames.append({
                "camera_id": fr.camera_id, "frame_idx": fr.frame_idx, "ts": fr.recorded_ts, "shape": tuple(fr.image.shape[:2]),
                "persons": [o.model_dump() for o in res.persons], "objects": [o.model_dump() for o in res.objects],
                "embs": np.asarray(embs, np.float16),
            })
            n += 1
            if args.log_every and n % args.log_every == 0:
                print(f"  {n} frames, {time.time() - t0:.0f} s", flush=True)
        for f in feeds:
            f.close()
        sessions.append(frames)
    meta = {
        "site": settings.site, "detector": settings.perception.detector, "fallback_detector": settings.perception.fallback_detector,
        "pose": settings.perception.pose, "sample_fps": settings.perception.sample_fps, "embedder": embedder.name,
        "appearance": getattr(embedder, "name", ""), "frames": n, "seconds": round(time.time() - t0, 1),
        "utc_offset_s": _local_utc_offset_s(), "window_s": [args.start_s, args.end_s],
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "wb") as fh:
        pickle.dump({"meta": meta, "sessions": sessions}, fh)
    print(f"cache written: {args.out} ({n} frames, {meta['seconds']} s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
