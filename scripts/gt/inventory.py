"""Quick inventory of the footage (task T3). The footage is only read.

    python scripts/gt/inventory.py --footage "E:/Footage"                       # everything (hours), resumable
    python scripts/gt/inventory.py --footage "E:/Footage" --cameras F07 --dates 2026-09-23   # a quick subset

Writes runs/gt/inventory/files.csv, coverage.csv and integrity.txt. The footage folder can also be given with the
PARALLAX_FOOTAGE environment variable. Thresholds for frozen and black pictures can be tuned after looking at the
median_change and mean_brightness columns; rerunning uses the cached scan and is quick.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from parallax.core.footage import FootageWriteRefused  # noqa: E402
from parallax.pipelines.data.common import DataPipelineError  # noqa: E402
from parallax.pipelines.gt.common import GtError, footage_root  # noqa: E402
from parallax.pipelines.gt.inventory import BLACK_LEVEL, FROZEN_DIFF, ROOMS_CSV, build_inventory  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--footage", help="footage folder (read only); or set PARALLAX_FOOTAGE")
    ap.add_argument("--out", default="runs/gt/inventory")
    ap.add_argument("--cameras-map", default="configs/sites/campus_cameras.yaml")
    ap.add_argument("--offsets", default="configs/sites/campus_clock_offsets.yaml")
    ap.add_argument("--rooms", default=ROOMS_CSV)
    ap.add_argument("--resolver", help="resolver CSV for digit only file names (parallax data resolve-bare-names)")
    ap.add_argument("--cameras", default="", help="only these camera codes, for example F07,F08")
    ap.add_argument("--dates", default="", help="only these dates, for example 2026-09-23")
    ap.add_argument("--workers", type=int, default=0)
    ap.add_argument("--sample-seconds", type=float, default=10.0, help="look at one keyframe every this many seconds; 0 reads every keyframe")
    ap.add_argument("--frozen-diff", type=float, default=FROZEN_DIFF)
    ap.add_argument("--black-level", type=float, default=BLACK_LEVEL)
    args = ap.parse_args()
    split = lambda s: {x.strip() for x in s.split(",") if x.strip()} or None  # noqa: E731
    try:
        summary = build_inventory(footage_root(args.footage), args.out, cameras=args.cameras_map, offsets=args.offsets,
                                  rooms_csv=args.rooms, resolver=args.resolver, only_cameras=split(args.cameras),
                                  only_dates=split(args.dates), workers=args.workers, frozen_diff=args.frozen_diff,
                                  black_level=args.black_level, sample_seconds=args.sample_seconds)
    except (GtError, FootageWriteRefused, DataPipelineError) as e:
        print(f"Error: {e}")
        return 2
    print(f"\n{summary['files']} files, classes {summary['classes']}, usable {summary['usable_hours']} hours")
    print(f"wrote {summary['out']}/files.csv and coverage.csv")
    if not summary["unchanged"]:
        print("WARNING: the footage folder changed while this ran, see integrity.txt")
        return 3
    print("footage folder unchanged (integrity.txt)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
