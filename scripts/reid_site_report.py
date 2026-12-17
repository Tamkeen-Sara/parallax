"""Module 2 numbers for one site, read from the store with no change to it.

Reports tracklets decided and by verdict, the unknown rate, and how many identities are new
(provisional, auto-enrolled) against known, as plain counts. It never fits or refits anything: no
calibration runs here, this only counts what Module 2 already decided during the live or replayed
run. Counts only, never a per-person row, a frame or a crop, so it is safe to run on campus data
and to paste its output anywhere.

    python scripts/reid_site_report.py --site configs/sites/campus_gpu.yaml
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from sqlalchemy import func, select  # noqa: E402

from parallax.core.config import load_settings  # noqa: E402
from parallax.core.context import Context  # noqa: E402
from parallax.core.store import docs  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--site", required=True, type=Path)
    args = ap.parse_args()

    settings = load_settings(args.site)
    ctx = Context.from_settings(settings)
    site_id = ctx.store._site("tracklet")

    with ctx.store.engine.connect() as conn:
        by_status = dict(
            conn.execute(
                select(docs.c.status, func.count())
                .where(docs.c.site_id == site_id, docs.c.kind == "tracklet")
                .group_by(docs.c.status)
            ).all()
        )
        n_identities = conn.execute(
            select(func.count()).where(
                docs.c.site_id == site_id, docs.c.kind == "identity", docs.c.status != "merged"
            )
        ).scalar()
        n_provisional = conn.execute(
            select(func.count()).where(
                docs.c.site_id == site_id, docs.c.kind == "identity", docs.c.status == "provisional"
            )
        ).scalar()

    decided = sum(by_status.values())
    known = by_status.get("known", 0)
    ambiguous = by_status.get("ambiguous", 0)
    unknown = by_status.get("unknown", 0)
    undecided = by_status.get(None, 0)

    print(f"Site: {site_id}")
    print(f"Tracklets decided: {decided} (known {known}, unknown {unknown}, ambiguous {ambiguous})")
    if undecided:
        print(f"Tracklets with no verdict yet: {undecided}")
    print(f"Unknown rate: {unknown / decided:.3f}" if decided else "Unknown rate: no decided tracklets yet")
    print(f"Identities: {n_identities} total, {n_provisional} new (provisional, auto-enrolled), {n_identities - n_provisional} known")
    print()
    print("This site has not been calibrated: its thresholds are the appearance bundle's generic")
    print("calibration, not fitted on this site's own labelled pairs (docs/mvp/BLOCKERS.md). The")
    print("12 second flat transit floor between every camera pair is a hand-authored stopgap, not a")
    print("fitted transition prior; see the 17 December 2026 worklog entry on cross-room trajectories.")
    print("These numbers are not refit here and are not compared against any ground truth.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
