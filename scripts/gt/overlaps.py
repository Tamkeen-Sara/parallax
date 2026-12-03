"""Times when linked cameras both have usable footage, and 10 minute candidate windows at class changeovers (T5).

    python scripts/gt/overlaps.py

Reads runs/gt/inventory/files.csv, configs/sites/campus_camera_links.yaml and the timetable. Writes runs/gt/overlaps.csv
and runs/gt/trajectory_candidates.csv. The camera links file must be filled in by the team first. Every candidate window
still needs the anchor check of the plan before it is labelled.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from parallax.pipelines.gt.common import GtError, read_csv, safe_output, write_csv  # noqa: E402
from parallax.pipelines.gt.overlaps import (CANDIDATE_COLUMNS, MARGIN_S, OVERLAP_COLUMNS, build_overlaps, camera_pairs,  # noqa: E402
                                            load_links)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--inventory", default="runs/gt/inventory/files.csv")
    ap.add_argument("--links", default="configs/sites/campus_camera_links.yaml")
    ap.add_argument("--timetable", default="configs/timetable/seecs_fall2026.csv")
    ap.add_argument("--out", default="runs/gt/overlaps.csv")
    ap.add_argument("--candidates", default="runs/gt/trajectory_candidates.csv")
    ap.add_argument("--margin", type=float, default=MARGIN_S, help="seconds cut from both ends of every overlap")
    args = ap.parse_args()
    try:
        links = load_links(args.links)
        overlaps, candidates = build_overlaps(read_csv(args.inventory), links, read_csv(args.timetable), args.margin)
    except (GtError, FileNotFoundError) as e:
        print(f"Error: {e}")
        return 2
    write_csv(safe_output(args.out), overlaps, OVERLAP_COLUMNS)
    write_csv(safe_output(args.candidates), candidates, CANDIDATE_COLUMNS)
    pairs = camera_pairs(links)
    if not pairs:
        print(f"No camera pairs: fill in {args.links} (entrance, corridor, corridor_doors). Empty tables were written.")
        return 0
    print(f"{len(pairs)} camera pairs, {len(overlaps)} overlap rows, {len(candidates)} candidate windows of 10 minutes")
    print(f"wrote {args.out} and {args.candidates}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
