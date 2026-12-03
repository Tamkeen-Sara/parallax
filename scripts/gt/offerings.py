"""Write the offering table from the timetable workbook (task T4).

    python scripts/gt/offerings.py --workbook "data/Timetable/<workbook>.xlsx"
    python scripts/gt/offerings.py --workbook "..." --sample 10     # also print 10 random rows to check by hand

The output, configs/timetable/seecs_offerings_fall2026.csv, holds teacher names and is git ignored. Keep it local.
The --sample rows are printed with names on purpose, for the hand check on your own screen.
"""

from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from parallax.pipelines.gt.common import DEFAULT_SEED, safe_output, write_csv  # noqa: E402
from parallax.pipelines.gt.offerings import COLUMNS, build_offerings, clashes  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workbook", required=True, type=Path)
    ap.add_argument("--out", default="configs/timetable/seecs_offerings_fall2026.csv")
    ap.add_argument("--sample", type=int, default=0)
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = ap.parse_args()
    off = build_offerings(args.workbook)
    write_csv(safe_output(args.out), off.rows, COLUMNS)
    named = sum(1 for r in off.rows if r["teacher"])
    print(f"wrote {args.out}: {len(off.rows)} classes in CR1 to CR7, {named} with a teacher, {len({r['section'] for r in off.rows})} sections (seed {args.seed})")
    found = clashes(off.rows)
    print(f"room clashes between sections: {len(found)}")
    for c in found:
        print(f"  {c}")
    for p in off.problems:
        print(f"note: {p}")
    if args.sample:
        for r in random.Random(args.seed).sample(off.rows, min(args.sample, len(off.rows))):
            print("  " + " | ".join(str(r[c]) for c in COLUMNS))
    return 1 if found else 0


if __name__ == "__main__":
    raise SystemExit(main())
