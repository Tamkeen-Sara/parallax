#!/usr/bin/env python3
"""Pre-screen of raw CCTV footage for Parallax, built to run on an ordinary CPU.

What it reads: the size of every video packet (no decoding needed) and the reference frames
(keyframes), which these recorders write about every two to three seconds. Each keyframe is shrunk
to a tiny grey image and compared with the previous keyframe to measure how much of the scene
changed. Nothing is saved except numbers. No frame, crop or thumbnail is ever written to disk, and
the summary uses anonymous camera codes (F01, F02, and so on) that match audit_footage.py.

It answers three questions: how fast this machine can read the footage, how busy each camera is
over the day, and whether the recorders agree about the time.

Motion only sees movement. A person sitting or standing still produces no change, so this stage
cannot say that a stretch is empty. It is a cheap first look and a speed test. A person detector
and a small hand-checked sample come later.

Setup:   pip install av numpy
Place this file in the same folder as audit_footage.py, which it imports.

Smoke test on three files:
    python prescreen_footage.py "D:/footage" --cameras F08 --dates 2026-09-23 --limit-files 3
Pilot on the outside cameras for two matching weekdays:
    python prescreen_footage.py "D:/footage" --cameras F08,F09,F10 --dates 2026-09-23,2026-09-30
"""
from __future__ import annotations

import argparse
import csv
import os
import sys
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from datetime import date, datetime
from itertools import combinations
from pathlib import Path

import numpy as np

import audit_footage as audit

try:
    import av
except ImportError:
    av = None

SMALL_WIDTH, SMALL_HEIGHT = 160, 90
PIXEL_CHANGE_LEVEL = 20
MOTION_LEVELS = (0.001, 0.005, 0.02)
MAX_LAG_MINUTES = 20


def scan_file(job: tuple) -> dict:
    """Read one video: packet sizes per time bucket and keyframe-to-keyframe change per bucket."""
    path, start_iso, bucket_seconds = job
    start = datetime.fromisoformat(start_iso)
    base = (start - start.replace(hour=0, minute=0, second=0, microsecond=0)).total_seconds()
    result = {"error": "", "bytes": {}, "motion": {}, "keyframes": 0, "decode_s": 0.0, "wall_s": 0.0,
              "size": 0}
    began = time.perf_counter()
    try:
        result["size"] = os.path.getsize(path)
        container = av.open(path)
    except Exception as exc:
        result["error"] = type(exc).__name__
        result["wall_s"] = time.perf_counter() - began
        return result
    bytes_by: dict[int, int] = defaultdict(int)
    motion_by: dict[int, list] = defaultdict(lambda: [0.0, 0, 0.0])
    decode_s, keyframes, previous = 0.0, 0, None
    try:
        stream = container.streams.video[0]
        stream.codec_context.skip_frame = "NONKEY"
        time_base = float(stream.time_base)
        origin = (stream.start_time or 0) * time_base

        def handle(frames) -> None:
            nonlocal keyframes, previous
            for frame in frames:
                if frame.pts is None:
                    continue
                bucket = int((base + frame.pts * time_base - origin) // bucket_seconds)
                small = frame.reformat(width=SMALL_WIDTH, height=SMALL_HEIGHT, format="gray").to_ndarray()
                keyframes += 1
                if previous is not None and previous.shape == small.shape:
                    diff = np.abs(small.astype(np.int16) - previous.astype(np.int16))
                    fraction = float((diff > PIXEL_CHANGE_LEVEL).mean())
                    cell = motion_by[bucket]
                    cell[0] += fraction
                    cell[1] += 1
                    cell[2] = max(cell[2], fraction)
                previous = small

        for packet in container.demux(stream):
            if packet.size and (packet.pts is not None or packet.dts is not None):
                stamp = packet.pts if packet.pts is not None else packet.dts
                bytes_by[int((base + stamp * time_base - origin) // bucket_seconds)] += packet.size
            tick = time.perf_counter()
            try:
                handle(packet.decode())
            except Exception:
                pass
            decode_s += time.perf_counter() - tick
    except Exception as exc:
        result["error"] = type(exc).__name__
    finally:
        container.close()
    result.update(bytes=dict(bytes_by), motion={k: tuple(v) for k, v in motion_by.items()},
                  keyframes=keyframes, decode_s=decode_s, wall_s=time.perf_counter() - began)
    return result


def zscore(values: np.ndarray) -> np.ndarray:
    valid = values[~np.isnan(values)]
    if len(valid) < 10 or valid.std() == 0:
        return np.full_like(values, np.nan)
    return (values - valid.mean()) / valid.std()


def lag_correlation(a: np.ndarray, b: np.ndarray, max_lag: int) -> dict[int, float]:
    """Correlation of a[i] with b[i + lag] for each lag, ignoring buckets where either is missing."""
    out = {}
    n = len(a)
    for lag in range(-max_lag, max_lag + 1):
        if abs(lag) >= n:
            out[lag] = float("nan")
            continue
        left, right = (a[:n - lag], b[lag:]) if lag >= 0 else (a[-lag:], b[:n + lag])
        mask = ~np.isnan(left) & ~np.isnan(right)
        out[lag] = float((left[mask] * right[mask]).mean()) if mask.sum() >= 60 else float("nan")
    return out


def offset_lines(series: dict, bucket_seconds: int) -> list[str]:
    """Estimate time offsets between cameras from their daily activity rhythm."""
    codes = sorted({code for code, _ in series})
    max_lag = int(MAX_LAG_MINUTES * 60 / bucket_seconds)
    rows = []
    for first, second in combinations(codes, 2):
        for signal, column in (("packet bytes", 0), ("keyframe change", 1)):
            per_day = []
            for day in sorted({d for c, d in series if c == first} & {d for c, d in series if c == second}):
                lo = min(min(series[(first, day)]), min(series[(second, day)]))
                hi = max(max(series[(first, day)]), max(series[(second, day)]))
                arrays = []
                for code in (first, second):
                    values = np.full(hi - lo + 1, np.nan)
                    for bucket, pair in series[(code, day)].items():
                        if pair[column] is not None:
                            values[bucket - lo] = pair[column]
                    arrays.append(zscore(values))
                per_day.append(lag_correlation(arrays[0], arrays[1], max_lag))
            if not per_day:
                continue
            lags = sorted(per_day[0])
            mean_corr = {lag: float(np.nanmean([d[lag] for d in per_day])) if not all(np.isnan(d[lag]) for d in per_day)
                         else float("nan") for lag in lags}
            usable = {k: v for k, v in mean_corr.items() if not np.isnan(v)}
            if not usable:
                continue
            best = max(usable, key=usable.get)
            far = [v for k, v in usable.items() if abs(k - best) > 6]
            rows.append([f"{first} to {second}", signal, len(per_day), f"{best * bucket_seconds:+d}",
                         f"{usable[best]:.2f}", f"{usable.get(0, float('nan')):.2f}",
                         f"{usable[best] - (sum(far) / len(far) if far else 0):.2f}"])
    lines = ["Clock offset estimate between cameras from the daily activity rhythm",
             "A positive offset means the second camera shows the same pattern later than the first. "
             "Real walking time between cameras adds under a minute or two, so offsets of several minutes "
             "are the real signal. A peak strength above about 0.15 means the match is clear."]
    lines.append(audit.table(["pair", "signal", "days", "offset seconds", "correlation at best", "correlation at 0",
                              "peak strength"], rows) if rows else "Not enough overlapping data for this estimate.")
    return lines


def main() -> int:
    parser = argparse.ArgumentParser(description="CPU pre-screen of footage. Writes numbers only.")
    parser.add_argument("root", type=Path, help="Folder that contains the camera folders.")
    parser.add_argument("--cameras", required=True, help="Folder codes from audit_footage.py, for example F08,F09,F10.")
    parser.add_argument("--dates", required=True, help="Comma separated dates, for example 2026-09-23,2026-09-30.")
    parser.add_argument("--out", type=Path, default=Path("prescreen_out"))
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    parser.add_argument("--bucket-seconds", type=int, default=30)
    parser.add_argument("--limit-files", type=int, default=0, help="Process only this many files, for a quick test.")
    parser.add_argument("--full-hours", type=float, default=847.0, help="Total camera-hours, used for the time projection.")
    parser.add_argument("--extensions", default=audit.DEFAULT_EXTENSIONS)
    parser.add_argument("--skip-dirs", default="Player")
    args = parser.parse_args()

    if av is None:
        print("The av package is missing. Install it with: pip install av numpy", file=sys.stderr)
        return 1
    if not args.root.is_dir():
        print(f"Folder not found: {args.root}", file=sys.stderr)
        return 1
    if audit.refuse_if_inside(args.root, args.out):
        print("Refusing to run: the output folder is inside the footage folder. "
              "Choose an --out folder somewhere else so the original footage is never touched.", file=sys.stderr)
        return 1
    wanted_codes = {c.strip().upper() for c in args.cameras.split(",") if c.strip()}
    try:
        wanted_dates = {date.fromisoformat(d.strip()) for d in args.dates.split(",") if d.strip()}
    except ValueError:
        print("Dates must look like 2026-09-23.", file=sys.stderr)
        return 1

    extensions = {e.strip().lower() for e in args.extensions.split(",") if e.strip()}
    skip_dirs = {d.strip().lower() for d in args.skip_dirs.split(",") if d.strip()}
    before = audit.snapshot_tree(args.root)
    print("Listing files, no content is read.", file=sys.stderr)
    recs, _, _, zips = audit.collect(args.root, extensions, skip_dirs)
    folder_codes = audit.assign_folder_codes(recs, zips)
    audit.resolve_bare_digits(recs, folder_codes)
    jobs_recs = sorted((r for r in recs if r.start and folder_codes[r.top_folder] in wanted_codes
                        and r.start.date() in wanted_dates), key=lambda r: (folder_codes[r.top_folder], r.start))
    unknown = wanted_codes - set(folder_codes.values())
    if unknown:
        print(f"Unknown camera codes: {', '.join(sorted(unknown))}", file=sys.stderr)
        return 1
    if args.limit_files:
        jobs_recs = jobs_recs[:args.limit_files]
    if not jobs_recs:
        print("No files matched those cameras and dates.", file=sys.stderr)
        return 1
    jobs = [(str(r.path), r.start.isoformat(), args.bucket_seconds) for r in jobs_recs]
    print(f"Scanning {len(jobs)} files with {args.workers} workers.", file=sys.stderr)

    started = time.perf_counter()
    results = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for done, result in enumerate(pool.map(scan_file, jobs), start=1):
            results.append(result)
            if done % 5 == 0 or done == len(jobs):
                elapsed = time.perf_counter() - started
                print(f"{done} of {len(jobs)} files, {elapsed / 60:.1f} min elapsed, "
                      f"about {elapsed / done * (len(jobs) - done) / 60:.1f} min left", file=sys.stderr)
    elapsed = time.perf_counter() - started

    buckets: dict[tuple, list] = defaultdict(lambda: [0, 0, 0.0, 0, 0.0])
    per_file = []
    for rec, res in zip(jobs_recs, results):
        code, day = folder_codes[rec.top_folder], rec.start.date()
        for bucket, size in res["bytes"].items():
            buckets[(code, day, bucket)][0] += size
        for bucket, (total, count, peak) in res["motion"].items():
            cell = buckets[(code, day, bucket)]
            cell[1] += count
            cell[2] += total
            cell[4] = max(cell[4], peak)
        per_file.append((code, day, rec, res))

    args.out.mkdir(parents=True, exist_ok=True)
    series: dict[tuple, dict] = defaultdict(dict)
    with open(args.out / "buckets.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["camera_code", "date", "bucket_start", "kilobytes_per_second", "keyframes",
                         "motion_mean", "motion_max"])
        for (code, day, bucket), (size, count, total, _, peak) in sorted(buckets.items()):
            kbps = size / 1000 / args.bucket_seconds
            motion = total / count if count else None
            seconds = bucket * args.bucket_seconds
            writer.writerow([code, day.isoformat(), f"{seconds // 3600:02d}:{seconds % 3600 // 60:02d}:{seconds % 60:02d}",
                             round(kbps, 2), count, round(motion, 5) if motion is not None else "", round(peak, 5)])
            series[(code, day)][bucket] = (float(np.log1p(kbps)), motion)
    with open(args.out / "files_scanned.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["camera_code", "date", "start", "size_bytes", "keyframes", "ms_per_keyframe",
                         "read_megabytes_per_second", "error"])
        for code, day, rec, res in per_file:
            ms = res["decode_s"] / res["keyframes"] * 1000 if res["keyframes"] else ""
            speed = res["size"] / 1e6 / res["wall_s"] if res["wall_s"] else ""
            writer.writerow([code, day.isoformat(), rec.start.isoformat(), res["size"], res["keyframes"],
                             round(ms, 1) if ms != "" else "", round(speed, 1) if speed != "" else "", res["error"]])

    lines = ["Parallax pre-screen summary", ""]
    covered = sum(1 for _ in buckets) * args.bucket_seconds / 3600
    ok_files = [x for x in per_file if not x[3]["error"]]
    lines.append("Run")
    lines.append(f"Files scanned: {len(per_file)} ({len(per_file) - len(ok_files)} with errors) for cameras "
                 f"{', '.join(sorted(wanted_codes))} on {', '.join(d.isoformat() for d in sorted(wanted_dates))}")
    lines.append(f"Workers: {args.workers}. Computer cores: {os.cpu_count()}. Bucket length: {args.bucket_seconds} s. "
                 f"A pixel counts as changed above {PIXEL_CHANGE_LEVEL} grey levels at {SMALL_WIDTH}x{SMALL_HEIGHT}.")
    lines.append(f"Footage covered: {covered:.1f} camera-hours in {elapsed / 60:.1f} minutes of computing")
    if elapsed > 0 and covered > 0:
        factor = covered / (elapsed / 3600)
        lines.append(f"Speed: {factor:.1f} camera-hours of footage per hour of computing. At this speed the full "
                     f"{args.full_hours:.0f} camera-hours would take about {args.full_hours / factor:.1f} hours.")
    errors = defaultdict(int)
    for _, _, _, res in per_file:
        if res["error"]:
            errors[res["error"]] += 1
    if errors:
        lines.append("Errors: " + ", ".join(f"{k} {v}" for k, v in errors.items()))
    lines.append("")

    lines.append("Reading speed by camera")
    rows = []
    for code in sorted(wanted_codes):
        mine = [x for x in ok_files if x[0] == code]
        ms = [x[3]["decode_s"] / x[3]["keyframes"] * 1000 for x in mine if x[3]["keyframes"]]
        mb = [x[3]["size"] / 1e6 / x[3]["wall_s"] for x in mine if x[3]["wall_s"]]
        kf = sum(x[3]["keyframes"] for x in mine)
        rows.append([code, len(mine), kf, f"{audit.percentile(ms, .5):.0f}" if ms else "n/a",
                     f"{audit.percentile(ms, .9):.0f}" if ms else "n/a",
                     f"{audit.percentile(mb, .5):.0f}" if mb else "n/a"])
    lines.append(audit.table(["camera", "files", "keyframes read", "ms per keyframe median", "ms per keyframe p90",
                              "megabytes per second read"], rows))
    lines.append("")

    lines.append("How much of the picture changes between keyframes, per camera (share of pixels, 30 second buckets)")
    rows = []
    for code in sorted(wanted_codes):
        motion = [v[1] for (c, _), data in series.items() if c == code for v in data.values() if v[1] is not None]
        kbps = [np.expm1(v[0]) for (c, _), data in series.items() if c == code for v in data.values()]
        if not motion:
            continue
        share = [f"{100 * sum(1 for m in motion if m > level) / len(motion):.0f}%" for level in MOTION_LEVELS]
        rows.append([code, len(motion), f"{audit.percentile(motion, .5):.4f}", f"{audit.percentile(motion, .9):.4f}",
                     f"{audit.percentile(motion, .99):.4f}"] + share +
                    [f"{audit.percentile(kbps, .1):.0f}", f"{audit.percentile(kbps, .5):.0f}",
                     f"{audit.percentile(kbps, .9):.0f}"])
    header = ["camera", "buckets", "median", "p90", "p99"] + [f"above {level}" for level in MOTION_LEVELS] + \
        ["kB/s p10", "kB/s median", "kB/s p90"]
    lines.append(audit.table(header, rows))
    lines.append("")

    lines.append("Average change by hour of the day, in percent of pixels (all selected days together)")
    hours = list(range(8, 18))
    rows = []
    for code in sorted(wanted_codes):
        cells = []
        for hour in hours:
            low, high = hour * 3600 // args.bucket_seconds, (hour + 1) * 3600 // args.bucket_seconds
            values = [v[1] for (c, _), data in series.items() if c == code for b, v in data.items()
                      if low <= b < high and v[1] is not None]
            cells.append(f"{100 * sum(values) / len(values):.2f}" if values else ".")
        rows.append([code] + cells)
    lines.append(audit.table(["camera"] + [f"{h:02d}h" for h in hours], rows))
    lines.append("")

    if len({code for code, _ in series}) >= 2:
        lines += offset_lines(series, args.bucket_seconds)
    after = audit.snapshot_tree(args.root)
    lines += [""] + audit.integrity_lines(before, after)
    summary = "\n".join(lines) + "\n"
    (args.out / "prescreen_summary.txt").write_text(summary, encoding="utf-8")
    print(summary)
    print(f"Files written to {args.out}: prescreen_summary.txt (safe to paste), buckets.csv and "
          f"files_scanned.csv (numbers only, no names or paths).", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
