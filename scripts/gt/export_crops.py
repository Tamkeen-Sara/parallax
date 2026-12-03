"""Crops of every local id from one finished item, into the shared gallery folder (task T8). Run it right after
each item is finished in CVAT, not at the end, so identities can be linked the same evening.

    python scripts/gt/export_task.py --task D001 --out "G:/My Drive/parallax_gt/exports" ...     # first, both formats
    python scripts/gt/export_crops.py --item D001 --export "G:/My Drive/parallax_gt/exports/D001/video.xml" \
        --gallery "G:/My Drive/parallax_gt/gallery"

The item id gives the session, camera and date from runs/gt/schedule.csv; the clip is runs/gt/clips/<item>.mp4.
Open a few crops afterwards to check they look right.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from parallax.core.footage import FootageWriteRefused  # noqa: E402
from parallax.pipelines.gt.common import GtError, read_csv  # noqa: E402
from parallax.pipelines.gt.crops import export_crops  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--item", required=True)
    ap.add_argument("--export", required=True, type=Path, help="the CVAT for video 1.1 XML of this item")
    ap.add_argument("--gallery", required=True, help="gallery folder, for example a Google Drive synced folder")
    ap.add_argument("--clip", type=Path, help="default runs/gt/clips/<item>.mp4")
    ap.add_argument("--schedule", default="runs/gt/schedule.csv")
    ap.add_argument("--session", help="session id, if the item is not in the schedule")
    ap.add_argument("--footage-root", help="also taken from PARALLAX_FOOTAGE; the gallery may not be inside it")
    args = ap.parse_args()
    rows = read_csv(args.schedule) if Path(args.schedule).exists() else []
    item = next((r for r in rows if r["item_id"] == args.item), None) or {"item_id": args.item, "session_id": args.session or ""}
    if args.session:
        item = {**item, "session_id": args.session}
    clip = args.clip or Path("runs/gt/clips") / f"{args.item}.mp4"
    try:
        report = export_crops(args.export.read_text(encoding="utf-8"), clip, args.gallery, item, args.footage_root)
    except (GtError, FootageWriteRefused, OSError) as e:
        print(f"Error: {e}")
        return 1
    print(f"wrote {report['written']} crops of {report['people']} people to {report['folder']} (meta.csv)")
    if report["fewer_than_three"]:
        print(f"note: fewer than three crops for {', '.join(report['fewer_than_three'])} (little visible)")
    if report["unnamed_tracks"]:
        print(f"WARNING: {report['unnamed_tracks']} person track(s) have no local_id; fill it in CVAT and export again")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
