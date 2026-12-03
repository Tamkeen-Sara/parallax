"""Draw the seeded labelling schedule (task T6).

    python scripts/gt/schedule.py --heldout-room CR5

Reads the inventory, the timetable and the trajectory candidates. Writes runs/gt/schedule.csv with the seed in
runs/gt/schedule_info.json, prints the balance tables and checks that no item falls outside usable footage.
Never edit the schedule by hand; change a parameter or the inputs and run it again.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from parallax.pipelines.gt.common import DEFAULT_SEED, GtError, read_csv, safe_output, write_csv  # noqa: E402
from parallax.pipelines.gt.overlaps import changeovers  # noqa: E402
from parallax.pipelines.gt.schedule import COLUMNS, Params, balance_tables, build_schedule, outside_usable  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--inventory", default="runs/gt/inventory/files.csv")
    ap.add_argument("--timetable", default="configs/timetable/seecs_fall2026.csv")
    ap.add_argument("--candidates", default="runs/gt/trajectory_candidates.csv")
    ap.add_argument("--out", default="runs/gt/schedule.csv")
    ap.add_argument("--annotators", default="Tamkeen,Sana,Furqan")
    ap.add_argument("--heldout-room", required=True, help="the classroom held out for test only, a team choice, for example CR5")
    ap.add_argument("--test-week", help="ISO week such as 2026-W40; the latest usable week by default")
    ap.add_argument("--val-week", help="ISO week used for validation; the week before the test week by default")
    ap.add_argument("--dense-classroom", type=int, default=45)
    ap.add_argument("--dense-corridor", type=int, default=30)
    ap.add_argument("--sessions", type=int, default=18)
    ap.add_argument("--per-person-sessions", type=int, default=7)
    ap.add_argument("--trajectory-windows", type=int, default=6)
    ap.add_argument("--double-fraction", type=float, default=0.15)
    ap.add_argument("--targeted-fraction", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = ap.parse_args()
    params = Params(annotators=[a.strip() for a in args.annotators.split(",") if a.strip()], heldout_room=args.heldout_room,
                    dense_classroom=args.dense_classroom, dense_corridor=args.dense_corridor, sessions=args.sessions,
                    per_person_sessions=args.per_person_sessions, trajectory_windows=args.trajectory_windows,
                    double_fraction=args.double_fraction, targeted_fraction=args.targeted_fraction, test_week=args.test_week,
                    val_week=args.val_week, seed=args.seed)
    try:
        inventory = read_csv(args.inventory)
        timetable = read_csv(args.timetable)
        candidates = read_csv(args.candidates) if Path(args.candidates).exists() else []
        from parallax.pipelines.gt.schedule import Footage

        marks = {d: [m.timestamp() for m in changeovers(timetable, d)] for d in Footage.from_inventory(inventory).days() if d.weekday() < 5}
        items, notes, info = build_schedule(inventory, timetable, candidates, params, marks)
    except (GtError, FileNotFoundError) as e:
        print(f"Error: {e}")
        return 2
    items.sort(key=lambda r: ({"session": 0, "dense": 1, "trajectory": 2, "double": 3}[r["type"]], r["item_id"]))
    out = safe_output(args.out)
    write_csv(out, items, COLUMNS)
    bad = outside_usable(items, info["footage"])
    (out.parent / "schedule_info.json").write_text(json.dumps(
        {"seed": info["seed"], "test_week": info["test_week"], "val_week": info["val_week"], "weeks": info["weeks"],
         "heldout_room": args.heldout_room, "items": len(items), "outside_usable": bad, "notes": notes}, indent=2), encoding="utf-8")
    print(balance_tables(items))
    print(f"\nweeks with footage: {', '.join(info['weeks'])}; test week {info['test_week']}, validation week {info['val_week']}, held out room {args.heldout_room}")
    for n in notes:
        print(f"note: {n}")
    print(f"items outside usable footage: {len(bad)}" + (f" ({', '.join(bad)})" if bad else ""))
    print(f"wrote {out} ({len(items)} items, seed {info['seed']})")
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
