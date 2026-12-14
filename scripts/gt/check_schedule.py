"""Check that scheduled items have continuous footage, without decoding or writing anything near the footage.

    python scripts/gt/check_schedule.py --footage <folder>

The recorders drop stretches of frames, so a file can cover a time range on paper while holding only a few
seconds of it. For each item this reads the packet timestamps inside its window (sessions: five 30 s probes)
and reports coverage, the share of the window that has frames with no gap longer than 0.5 s.
Writes runs/gt/schedule_check.csv: item_id, type, camera, coverage, longest_gap_s, verdict (ok, gappy, missing).
"""
from __future__ import annotations
import argparse, csv, os, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from parallax.pipelines.gt.clips import item_times, pieces, sources_by_camera  # noqa: E402
from parallax.pipelines.gt.common import read_csv  # noqa: E402

GAP = 0.5


def packet_times(path: Path, lo: float, hi: float) -> list[float]:
    import av
    with av.open(str(path)) as c:
        s = c.streams.video[0]
        o, tb = s.start_time or 0, float(s.time_base)
        c.seek(o + int(max(0.0, lo - 60) / tb), stream=s, backward=True)
        out = []
        for p in c.demux(s):
            if p.pts is None:
                continue
            t = (p.pts - o) * tb
            if t >= hi:
                break
            if t >= lo:
                out.append(t)
        return out


def window_stats(parts, root, a, b):
    covered, longest = 0.0, 0.0
    for src, lo, hi in parts:
        ts = packet_times(root / src.rel_path, lo, hi)
        edges = [lo] + ts + [hi]
        for x, y in zip(edges, edges[1:]):
            d = y - x
            if d <= GAP:
                covered += d
            longest = max(longest, d)
    return covered / max(b - a, 1e-6), longest


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--footage", default=os.environ.get("PARALLAX_FOOTAGE"))
    ap.add_argument("--schedule", default="runs/gt/schedule.csv")
    ap.add_argument("--inventory", default="runs/gt/inventory/files.csv")
    ap.add_argument("--out", default="runs/gt/schedule_check.csv")
    ap.add_argument("--min-coverage", type=float, default=0.9)
    ap.add_argument("--items", default="")
    a = ap.parse_args()
    root = Path(a.footage)
    out = (ROOT / a.out).resolve()
    if root.resolve() in out.parents:
        sys.exit("refusing to write inside the footage folder")
    srcs = sources_by_camera(read_csv(ROOT / a.inventory))
    only = set(filter(None, a.items.split(",")))
    items = [r for r in read_csv(ROOT / a.schedule) if not only or r["item_id"] in only]

    def check(it):
        s, e = item_times(it)
        wins = [(s + (e - s - 30) * k / 4, s + (e - s - 30) * k / 4 + 30) for k in range(5)] if it["type"] == "session" else [(s, e)]
        cov, gap = [], 0.0
        try:
            for x, y in wins:
                ps = pieces(srcs.get(it["camera"], []), x, y)
                c, g = window_stats(ps, root, x, y) if ps else (0.0, y - x)
                cov.append(c)
                gap = max(gap, g)
        except Exception as ex:
            return dict(item_id=it["item_id"], type=it["type"], camera=it["camera"], coverage="", longest_gap_s="", verdict=f"error {type(ex).__name__}")
        c = min(cov)
        v = "missing" if c < 0.05 else "gappy" if c < a.min_coverage else "ok"
        return dict(item_id=it["item_id"], type=it["type"], camera=it["camera"], coverage=round(c, 3), longest_gap_s=round(gap, 1), verdict=v)

    with ThreadPoolExecutor(8) as ex:
        rows = list(ex.map(check, items))
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    from collections import Counter
    print(Counter(r["verdict"] for r in rows), "->", out)


if __name__ == "__main__":
    main()
