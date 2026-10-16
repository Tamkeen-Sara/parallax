"""Merge one perception cache into another, for example a camera added after the GPU run.

Caches key frames by camera and wall-clock time, and a cache built on Kaggle stores timestamps in
UTC while one built on the laptop uses the laptop's time zone (``meta.utc_offset_s``). The added
frames are shifted onto the base cache's clock, put into the session of the same day, and sorted
by time. The appearance model must be the same in both caches, otherwise embeddings would not be
comparable, so a mismatch stops the merge.

    python scripts/merge_perception_cache.py runs/perception_cache/trained/campus_cache.pkl runs/perception_cache/cam05_cache.pkl
"""

from __future__ import annotations

import argparse
import datetime as dt
import pickle
import sys
from pathlib import Path


def merge(base_path: Path, add_path: Path, out_path: Path) -> dict:
    base = pickle.loads(base_path.read_bytes())
    add = pickle.loads(add_path.read_bytes())
    if base["meta"].get("appearance") != add["meta"].get("appearance"):
        raise SystemExit(f"appearance models differ: {base['meta'].get('appearance')} vs {add['meta'].get('appearance')}")
    shift = float(add["meta"].get("utc_offset_s") or 0.0) - float(base["meta"].get("utc_offset_s") or 0.0)
    added_cams = {f["camera_id"] for s in add["sessions"] for f in s}
    sessions = [[f for f in s if f["camera_id"] not in added_cams] for s in base["sessions"]]

    def day(ts: float) -> str:
        return dt.datetime.fromtimestamp(ts, dt.timezone.utc).strftime("%Y-%m-%d")

    by_day = {day(s[0]["ts"]): s for s in sessions if s}
    n = 0
    for s in add["sessions"]:
        for f in s:
            f = dict(f, ts=f["ts"] + shift)
            f["persons"] = [dict(p, ts=p["ts"] + shift) if "ts" in p else p for p in f["persons"]]
            f["objects"] = [dict(o, ts=o["ts"] + shift) if "ts" in o else o for o in f["objects"]]
            target = by_day.get(day(f["ts"]))
            if target is None:
                target = by_day[day(f["ts"])] = []
                sessions.append(target)
            target.append(f)
            n += 1
    for s in sessions:
        s.sort(key=lambda f: f["ts"])
    sessions.sort(key=lambda s: s[0]["ts"])
    base["sessions"] = sessions
    base["meta"]["frames"] = sum(len(s) for s in sessions)
    base["meta"].setdefault("merged", []).append({"from": str(add_path), "cameras": sorted(added_cams), "frames": n, "shift_s": shift})
    out_path.write_bytes(pickle.dumps(base))
    return {"added_frames": n, "cameras": sorted(added_cams), "shift_s": shift, "frames": base["meta"]["frames"]}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("base")
    ap.add_argument("add")
    ap.add_argument("--out", default=None, help="defaults to overwriting the base cache")
    a = ap.parse_args(argv)
    print(merge(Path(a.base), Path(a.add), Path(a.out or a.base)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
