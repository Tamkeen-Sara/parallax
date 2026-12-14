"""Cut the schedule's 30 second clips into runs/gt/clips (task T7). The footage is only read.

    python scripts/gt/cut_clips.py --footage "E:/Footage"                    # every dense, trajectory and double item
    python scripts/gt/cut_clips.py --footage "E:/Footage" --items D001,D002  # a few, for the clock check

For each item <item_id>.mp4 and <item_id>.json (source file, offset, on screen start, duration) are written. Session
items get only the JSON: they are watched from the source files. After cutting, open three clips and check that the
on-screen clock in the first frame matches the on_screen_start in the JSON.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from parallax.core.footage import FootageWriteRefused  # noqa: E402
from parallax.pipelines.gt.clips import cut_schedule  # noqa: E402
from parallax.pipelines.gt.common import GtError, footage_root, read_csv  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--footage", help="footage folder (read only); or set PARALLAX_FOOTAGE")
    ap.add_argument("--schedule", default="runs/gt/schedule.csv")
    ap.add_argument("--inventory", default="runs/gt/inventory/files.csv")
    ap.add_argument("--out", default="runs/gt/clips")
    ap.add_argument("--items", default="", help="only these item ids, comma separated")
    ap.add_argument("--force", action="store_true", help="cut again even if the clip exists")
    ap.add_argument("--fps", type=float, default=5.0, help="frame rate of the clips (team rule: 5); 0 keeps the source rate")
    args = ap.parse_args()
    try:
        only = {x.strip() for x in args.items.split(",") if x.strip()} or None
        report = cut_schedule(read_csv(args.schedule), read_csv(args.inventory), footage_root(args.footage), args.out, only=only, force=args.force, fps=args.fps or None)
    except (GtError, FootageWriteRefused, FileNotFoundError) as e:
        print(f"Error: {e}")
        return 2
    print(f"cut {len(report['cut'])}, skipped {len(report['skipped'])} (already there or session items), failed {len(report['failed'])}")
    for iid, why in report["failed"]:
        print(f"  failed {iid}: {why}")
    print(f"wrote {report['out']}")
    if not report["unchanged"]:
        print("WARNING: the footage folder changed while this ran")
        return 3
    print("footage folder unchanged")
    return 1 if report["failed"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
