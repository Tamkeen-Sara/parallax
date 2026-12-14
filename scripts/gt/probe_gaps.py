"""Probe classroom files for recorder frame dropouts and record the usable stretches (read only on footage).

    python scripts/gt/probe_gaps.py --footage <folder> --from 2026-09-22 --to 2026-09-26 --cameras F01,F02,F03,F04,F05

Every --step seconds a --win second window is read at the packet level. A probe is good when packets cover at
least 90 percent of it with no gap over 0.5 s. Results append to runs/gt/inventory/gap_probes.csv and files
already probed are skipped, so the script can be rerun until done.
"""
from __future__ import annotations
import argparse, csv, os, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from parallax.pipelines.gt.common import read_csv  # noqa: E402

GAP = 0.5


def probe(path: Path, dur: float, step: float, win: float):
    import av
    rows = []
    with av.open(str(path)) as c:
        s = c.streams.video[0]
        o, tb = s.start_time or 0, float(s.time_base)
        t0 = 0.0
        while t0 + win <= dur:
            c.seek(o + int(max(0.0, t0 - 30) / tb), stream=s, backward=True)
            ts = []
            for p in c.demux(s):
                if p.pts is None:
                    continue
                t = (p.pts - o) * tb
                if t >= t0 + win:
                    break
                if t >= t0:
                    ts.append(t)
            edges = [t0] + ts + [t0 + win]
            cov = sum(y - x for x, y in zip(edges, edges[1:]) if y - x <= GAP) / win
            rows.append((round(t0, 1), round(cov, 3)))
            t0 += step
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--footage", default=os.environ.get("PARALLAX_FOOTAGE"))
    ap.add_argument("--inventory", default="runs/gt/inventory/files.csv")
    ap.add_argument("--out", default="runs/gt/inventory/gap_probes.csv")
    ap.add_argument("--from", dest="d0", required=True)
    ap.add_argument("--to", dest="d1", required=True)
    ap.add_argument("--cameras", default="F01,F02,F03,F04,F05")
    ap.add_argument("--step", type=float, default=300)
    ap.add_argument("--win", type=float, default=20)
    ap.add_argument("--budget", type=float, default=150, help="stop starting new files after this many seconds")
    a = ap.parse_args()
    root, out = Path(a.footage), ROOT / a.out
    cams = set(a.cameras.split(","))
    done = {r["video_id"] for r in read_csv(out)} if out.exists() else set()
    todo = [r for r in read_csv(ROOT / a.inventory) if r["camera"] in cams and a.d0 <= r["date"] <= a.d1 and r["video_id"] not in done]
    t_start = time.time()
    new = not out.exists()
    f = open(out, "a", newline="")
    w = csv.writer(f)
    if new:
        w.writerow(["video_id", "camera", "date", "offset_s", "coverage"])

    def job(r):
        if time.time() - t_start > a.budget:
            return r, None
        try:
            return r, probe(root / r["rel_path"], float(r["duration_s"]), a.step, a.win)
        except Exception:
            return r, [(-1, -1)]

    n = 0
    with ThreadPoolExecutor(8) as ex:
        for r, rows in ex.map(job, todo):
            if rows is None:
                continue
            for off, cov in rows or [(0, -1)]:
                w.writerow([r["video_id"], r["camera"], r["date"], off, cov])
            f.flush()
            n += 1
    print(f"probed {n} files, {len(todo) - n} left")


if __name__ == "__main__":
    main()
