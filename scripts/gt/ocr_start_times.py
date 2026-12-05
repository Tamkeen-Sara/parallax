"""Read the on-screen clock of videos whose file names carry no time, and write a resolver file.

    python scripts/gt/ocr_start_times.py --footage <footage folder> --cameras F01,F02,F03,F04,F05 \
        --from 2026-09-17 --to 2026-10-14

Reads one frame near the start of each unresolved video (read only), crops the timestamp in the top left,
and reads it with tesseract. Writes runs/gt/inventory/ocr_times.csv (resumable) and a resolver file
runs/gt/inventory/resolver_ocr.csv for parallax data index (start_time_source "manual").
Files whose clock cannot be read after several tries stay unresolved and are left out of sampling
(name order is not time order on these recorders, so neighbours cannot fill them). Nothing is ever written inside the footage folder.
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import os
import re
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PAT = re.compile(r"(\d{2})-(\d{2})-(\d{4})\D+?(\d{1,2}):(\d{2})(?::?(\d{2}))?\s*([AP])?")


def safe_out(path: Path, footage: Path) -> Path:
    p, f = path.resolve(), footage.resolve()
    if p == f or f in p.parents:
        sys.exit(f"refusing to write inside the footage folder: {p}")
    return p


CROPS = ("iw*0.34:ih*0.04:iw*0.042:0", "iw*0.53:ih*0.045:iw*0.46:0")  # top left (CR1 style), top right (CR2 style)


def read_clock(video: Path, seek: float, level: int, crop: str) -> tuple[str, str]:
    with tempfile.TemporaryDirectory() as td:
        png = Path(td) / "ts.png"
        vf = f"crop={crop},scale=iw*3:ih*3,format=gray,lutyuv=y='if(gt(val,{level}),0,255)'"
        r = subprocess.run(["ffmpeg", "-loglevel", "error", "-ss", str(seek), "-i", str(video), "-frames:v", "1", "-vf", vf, "-y", str(png)],
                           capture_output=True, timeout=120)
        if r.returncode or not png.exists():
            return "", "frame_error"
        t = subprocess.run(["tesseract", str(png), "-", "--psm", "7", "-c",
                            "tessedit_char_whitelist=0123456789-: APMFriSatSunMonTueWedThu"],
                           capture_output=True, text=True, timeout=120)
        return t.stdout.strip(), "ok"


def parse(text: str, day: dt.date):
    m = PAT.search(text)
    if not m:
        return None, "no_match"
    d, mo, y, hh, mm, ss, ap = m.groups()
    try:
        date = dt.date(int(y), int(mo), int(d))
    except ValueError:
        return None, "bad_date"
    h = int(hh)
    if ap == "P" and h < 12:
        h += 12
    if ap == "A" and h == 12:
        h = 0
    if ap is None and 1 <= h <= 7:
        h += 12  # classes run 08:00 to 18:00, so a bare 1 to 7 is afternoon
    if date != day or not (0 <= h < 24 and int(mm) < 60):
        return None, "date_mismatch" if date != day else "bad_time"
    sec = int(ss) if ss and int(ss) < 60 else 0
    return dt.datetime(day.year, day.month, day.day, h, int(mm), sec), ("ok" if ss else "no_seconds")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--footage", default=os.environ.get("PARALLAX_FOOTAGE"))
    ap.add_argument("--index", default="runs/gt/inventory/index/footage_index.csv")
    ap.add_argument("--out", default="runs/gt/inventory")
    ap.add_argument("--cameras", default="F01,F02,F03,F04,F05")
    ap.add_argument("--from", dest="d0", default="2026-09-17")
    ap.add_argument("--to", dest="d1", default="2026-10-14")
    ap.add_argument("--limit", type=int, default=0, help="read at most this many new files this run (resume later)")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--retry-failed", action="store_true", help="read again every file whose clock was not read")
    a = ap.parse_args()
    footage = Path(a.footage)
    out = safe_out(ROOT / a.out, footage)
    out.mkdir(parents=True, exist_ok=True)
    raw_path, res_path = out / "ocr_times.csv", out / "resolver_ocr.csv"
    cams = set(a.cameras.split(","))
    d0, d1 = dt.date.fromisoformat(a.d0), dt.date.fromisoformat(a.d1)
    rows = []
    for r in csv.DictReader(open(ROOT / a.index, encoding="utf-8")):
        if r["start_time"] or r["camera_code"] not in cams:
            continue
        m = re.search(r"/(\d{1,2} \w{3} \d{4})/", "/" + r["rel_path"])
        if not m:
            continue
        day = dt.datetime.strptime(m.group(1), "%d %b %Y").date()
        if d0 <= day <= d1:
            rows.append((r, day))
    done = {}
    if raw_path.exists():
        for r in csv.DictReader(open(raw_path, encoding="utf-8")):
            done[r["rel_path"]] = r
    if a.retry_failed:
        done = {k: v for k, v in done.items() if v["ocr_time"]}
        with open(raw_path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=["rel_path", "camera", "date", "stem", "duration_s", "ocr_text", "ocr_time", "status"])
            w.writeheader()
            w.writerows(done.values())
    todo = [(r, d) for r, d in rows if r["rel_path"] not in done]
    if a.limit:
        todo = todo[: a.limit]
    print(f"{len(rows)} unresolved files in scope, {len(done)} already read, reading {len(todo)} now")

    def work(item):
        r, day = item
        text, t, why = "", None, "no_read"
        for crop in CROPS:
            for seek, level in ((0.5, 200), (0.5, 180), (3.0, 200), (3.0, 220), (8.0, 190)):
                text, status = read_clock(footage / r["rel_path"], seek, level, crop)
                if status != "ok":
                    why = status
                    continue
                t, why = parse(text, day)
                if t is not None:
                    break
            if t is not None:
                break
        return {"rel_path": r["rel_path"], "camera": r["camera_code"], "date": day.isoformat(), "stem": Path(r["rel_path"]).stem,
                "duration_s": r["duration_s"], "ocr_text": text, "ocr_time": t.isoformat() if t else "", "status": why}

    new = not raw_path.exists()
    with open(raw_path, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["rel_path", "camera", "date", "stem", "duration_s", "ocr_text", "ocr_time", "status"])
        if new:
            w.writeheader()
        with ThreadPoolExecutor(a.workers) as ex:
            for res in ex.map(work, todo):
                w.writerow(res)
                done[res["rel_path"]] = res
    # resolver: read times, then fill unread files from neighbours by name order and durations
    by_day: dict = {}
    for r in done.values():
        by_day.setdefault((r["camera"], r["date"]), []).append(r)
    out_rows, counts = [], {"read": 0, "inferred": 0, "missing": 0}
    for (cam, date), items in sorted(by_day.items()):
        items.sort(key=lambda x: x["stem"])
        times = [dt.datetime.fromisoformat(x["ocr_time"]) if x["ocr_time"] else None for x in items]
        for i, x in enumerate(items):
            t, src = times[i], "read"
            if t is None:
                counts["missing"] += 1
                continue
            counts[src] += 1
            out_rows.append({"folder_code": cam, "date_folder": date, "digits": x["stem"],
                             "start_time": t.replace(tzinfo=dt.timezone(dt.timedelta(hours=5))).isoformat(),
                             "start_time_source": "manual", "how": src})
    with open(res_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["folder_code", "date_folder", "digits", "start_time", "start_time_source", "how"])
        w.writeheader()
        w.writerows(out_rows)
    print(f"resolver {res_path}: {counts}; files left to read: {len(rows) - len(done)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
