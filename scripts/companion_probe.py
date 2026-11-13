"""Check whether a store from a live run holds companions, without running anything on it.

It reads a copy of a Parallax store (read only), rebuilds the motion of every decided tracklet from
its stored boxes, and finds pairs of identities that walked together on one camera: close, moving
alike, for at least the configured number of seconds. It then counts how many pairs repeat on at
least two distinct days, which is what the companion prior needs before an edge counts.

It never writes to the store. Copy the database first and pass the copy:

    python scripts/companion_probe.py --db <copy of parallax.db> --out runs/companion_probe.json

Only identities with a global id take part, so the answer depends on the run being probed.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import sqlite3
from collections import Counter, defaultdict
from pathlib import Path

from parallax.core.config import ReIDConfig
from parallax.modules.reid.companion import make_trace, pair_key, shared_walking_seconds


def read_docs(db: Path, kind: str) -> list[dict]:
    con = sqlite3.connect(f"file:{db.as_posix()}?mode=ro", uri=True)
    try:
        return [json.loads(r[0]) for r in con.execute("select doc from docs where kind=?", (kind,))]
    finally:
        con.close()


def probe(db: Path, cfg: ReIDConfig | None = None) -> dict:
    cfg = cfg or ReIDConfig()
    tracklets = {t["tracklet_id"]: t for t in read_docs(db, "tracklet")}
    boxes = {b["tracklet_id"]: b for b in read_docs(db, "track_boxes")}
    traces = []
    for tid, t in tracklets.items():
        b = boxes.get(tid)
        if not t.get("global_id") or not b:
            continue
        tr = make_trace(tid, t["global_id"], t["camera_id"], t["start_ts"], t["end_ts"], b["boxes"], b["ts"])
        if tr is not None:
            traces.append((tr, dt.datetime.fromtimestamp(t["start_ts"]).strftime("%Y-%m-%d")))
    by_cam: dict[str, list] = defaultdict(list)
    for tr, day in traces:
        by_cam[tr.camera_id].append((tr, day))
    overlapping = 0
    pairs: dict[tuple[str, str], dict[str, float]] = defaultdict(lambda: defaultdict(float))
    for items in by_cam.values():
        items.sort(key=lambda x: x[0].start)
        for i, (a, day) in enumerate(items):
            for b, _ in items[i + 1:]:
                if b.start > a.end:
                    break
                if a.gid == b.gid:
                    continue
                overlapping += 1
                secs = shared_walking_seconds(a, b, cfg)
                if secs > 0:
                    pairs[pair_key(a.gid, b.gid)][day] += secs
    days = sorted({d for _, d in traces})
    repeated = {k: v for k, v in pairs.items() if len(v) >= cfg.companion_min_days}
    all_days = Counter(dt.datetime.fromtimestamp(t["start_ts"]).strftime("%Y-%m-%d") for t in tracklets.values())
    verdict = (
        "The data can support the prior: pairs repeat on two or more days."
        if repeated
        else (
            "The data cannot support the prior. It spans fewer than two days, so no pair can reach the distinct day minimum."
            if len(days) < cfg.companion_min_days
            else "No pair walked together on two or more distinct days in this run."
        )
    )
    return {
        "db": str(db),
        "tracklets": len(tracklets),
        "tracklets_with_boxes_and_id": len(traces),
        "days": days,
        "tracklets_per_day": dict(sorted(all_days.items())),
        "cameras": {c: len(v) for c, v in sorted(by_cam.items())},
        "overlapping_pairs_on_one_camera": overlapping,
        "pairs_walking_together_at_least_once": len(pairs),
        "pairs_on_min_distinct_days": len(repeated),
        "strongest_single_day_pairs": [
            {"pair": list(k), "seconds_by_day": {d: round(s, 1) for d, s in v.items()}} for k, v in sorted(pairs.items(), key=lambda kv: -sum(kv[1].values()))[:10]
        ],
        "conclusion": verdict,
        "settings": {k: getattr(cfg, k) for k in ("companion_min_seconds", "companion_max_distance", "companion_min_days")},
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--db", required=True, help="a copy of a parallax.db (opened read only)")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    res = probe(Path(args.db))
    text = json.dumps(res, indent=2)
    print(text)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(text)


if __name__ == "__main__":
    main()
