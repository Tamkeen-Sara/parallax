"""UG corridor whole-day occupancy report: detection and tracking only, no identities.

Addendum item 3: people count over time, the busiest moments, and a per-camera position heatmap
for the UG corridor on 17 September 2026, at 0.5 fps. This never runs the appearance embedder or
any identity channel, and the output below holds counts and box positions only, nothing that
names or distinguishes a person. Every number in the report is a count, not an identity.

    python scripts/ug_occupancy_report.py --site configs/sites/campus_occupancy.yaml \
        --out runs/campus_occupancy/report.json

Nothing is written inside the footage folder: FootageGuard checks the output path against every
camera's source directory before the run starts.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from parallax.core.config import load_settings  # noqa: E402
from parallax.core.footage import FootageGuard  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--site", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--bucket-s", type=float, default=60.0, help="Width of a time bucket for the count-over-time series")
    ap.add_argument("--grid", default="32x24", help="WIDTHxHEIGHT cells for the position heatmap")
    ap.add_argument("--top-n", type=int, default=10, help="How many busiest buckets to report")
    ap.add_argument("--log-every", type=int, default=200)
    ap.add_argument("--limit-files", type=int, default=0, help="For a smoke test: only the first N camera entries")
    args = ap.parse_args()

    gw, gh = (int(x) for x in args.grid.lower().split("x"))

    from parallax.pipelines.annotation.auto import _make_feed
    from parallax.perception.pipeline import Perception
    from parallax.perception.video import merged_feeds

    settings = load_settings(args.site)
    cameras = settings.cameras[: args.limit_files] if args.limit_files else settings.cameras
    FootageGuard.for_roots([Path(c.source).parent for c in cameras]).check_output(args.out.parent)

    perception = Perception(settings.perception)
    feeds = [_make_feed(cam, settings.perception.sample_fps, (0.0, None)) for cam in cameras]

    buckets: dict[int, int] = {}
    heatmap = np.zeros((gh, gw), dtype=np.int64)
    n_frames = 0
    n_boxes = 0
    t0 = time.time()
    for fr in merged_feeds(feeds):
        res = perception(fr)
        n = len(res.persons)
        n_boxes += n
        b = int(fr.recorded_ts // args.bucket_s)
        buckets[b] = buckets.get(b, 0) + n
        h, w = fr.image.shape[:2]
        for o in res.persons:
            x0, y0, x1, y1 = o.bbox.as_list()
            cx, cy = (x0 + x1) / 2.0, (y0 + y1) / 2.0
            gx = min(gw - 1, max(0, int(cx / w * gw)))
            gy = min(gh - 1, max(0, int(cy / h * gh)))
            heatmap[gy, gx] += 1
        n_frames += 1
        if args.log_every and n_frames % args.log_every == 0:
            print(f"  {n_frames} frames, {time.time() - t0:.0f} s", flush=True)
    for f in feeds:
        f.close()

    series = [{"bucket_start_ts": b * args.bucket_s, "count": c} for b, c in sorted(buckets.items())]
    busiest = sorted(series, key=lambda r: -r["count"])[: args.top_n]
    report = {
        "label": "counts, not identities",
        "site": settings.site,
        "camera": "ug01",
        "date": "2026-09-17",
        "sample_fps": settings.perception.sample_fps,
        "bucket_s": args.bucket_s,
        "frames": n_frames,
        "total_person_boxes": n_boxes,
        "seconds_to_run": round(time.time() - t0, 1),
        "count_over_time": series,
        "busiest_moments": busiest,
        "heatmap": {"grid": [gw, gh], "counts": heatmap.tolist()},
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"report written: {args.out} ({n_frames} frames, {n_boxes} boxes, {report['seconds_to_run']} s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
