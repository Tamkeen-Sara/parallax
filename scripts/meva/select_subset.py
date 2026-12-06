"""Choose the MEVA cameras and clips for Phase A site A, and print the download size first.

Site A must carry every kind of truth the Phase A suites use, at the same time on the same cameras:
MEVID identities (Re-ID), Kitware evaluation level activity labels (anomaly and activity), and actor
GPS logs (trajectories). Only the March 2018 session has all three, because the activity labels and
the GPS logs were released for March only. MEVID gives no clip of each track, only its camera, so a
clip counts as MEVID footage when it is in MEVID's list of supporting clips.

The selection:

1. Candidate clips are March clips that are in the MEVID clip list, have Kitware activity labels,
   and fall in a five-minute slot that has a GPS file.
2. For every day and every window of ``--window-slots`` consecutive candidate slots, the cameras
   with candidate clips in at least ``--min-coverage`` of the window's slots are found. MEVID's
   March clips are scattered over the day rather than continuous, so the defaults (24 slots, a
   third of them) take the labelled part of a whole day.
3. A window is valid when it has 8 to 12 such cameras, both indoor and outdoor views, at least one
   pair of overlapping views (two cameras of one MEVA camera set) and a chain of at least three
   views that do not overlap (cameras of three different sets or none). Valid windows are ranked by
   the number of MEVID tracklets on their cameras, then by camera models available, then by the
   number of cameras; the seed breaks remaining ties and chooses among cameras when there are more
   than ``--max-cameras``.
4. ``--days 2`` (the default) adds the best window of another day, keeping only the cameras of the
   first day, so the same views are seen on two days for cross day Re-ID.

The script downloads only small public metadata (a few megabytes, cached in ``--cache``), never
video. It prints the chosen clips and their total size, and writes ``--out`` (JSON), which the
Kaggle notebook reads to download exactly those clips.

    python scripts/meva/select_subset.py --out configs/meva/site_a_selection.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Optional

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from parallax.pipelines.data.meva import select  # noqa: E402


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--cache", type=Path, default=Path("data/meva_a/raw"), help="folder for the small metadata files")
    ap.add_argument("--out", type=Path, default=Path("configs/meva/site_a_selection.json"))
    ap.add_argument("--days", type=int, choices=(1, 2), default=2)
    ap.add_argument("--window-slots", type=int, default=24, help="consecutive candidate five-minute slots per window")
    ap.add_argument("--min-coverage", type=float, default=0.3, help="share of the window's slots a camera must have clips in")
    ap.add_argument("--min-cameras", type=int, default=8)
    ap.add_argument("--max-cameras", type=int, default=12)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    sel = select(a.cache, a.days, a.window_slots, a.min_coverage, a.min_cameras, a.max_cameras, a.seed)
    for w in sel["windows"]:
        print(f"{w['date']} {w['slots'][0][11:]} to {w['slots'][-1][11:]} (+5 min): {len(w['cameras'])} cameras {', '.join(w['cameras'])}")
        print(f"  indoor {w['indoor']}, outdoor {w['outdoor']}, overlapping sets {w['overlapping_sets']}")
    for cam in sel["cameras"]:
        n = sum(1 for c in sel["clips"] if c["camera"] == cam["camera"])
        print(f"  {cam['camera']}: {n} clips, {cam['mevid_tracklets_all_dates']} MEVID tracklets on all dates, camera model {'yes' if cam['camera_model'] else 'no'}")
    print(f"{len(sel['clips'])} clips, {sel['total_bytes'] / 1e9:.1f} GB to download, {len(sel['gps_slots'])} GPS slots")
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(sel, indent=1))
    print(f"selection written to {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
