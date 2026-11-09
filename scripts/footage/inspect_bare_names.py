"""Read-only diagnostic for video files whose names contain only digits.

The audit found that these names are not timestamps. This script asks a different question: does the
file itself remember when it was recorded? It reads only the container header with ffprobe, which
means the duration and the creation_time tag. No picture is decoded and no file is opened for writing.

For every camera folder and date folder it reports how many such files exist, how many hours they
add up to, whether creation_time is present, whether it agrees with the date folder, and whether the
order of the names matches the order of the creation times. It also compares how fast the digits
grow from one file to the next with the file durations, which shows whether the digits are a counter,
a clock or something else.

Everything is written under --out only. summary_bare_names.txt is safe to paste. bare_names.csv holds
anonymous numbers only (folder code, date, digits, duration, creation time).

Usage:
    python inspect_bare_names.py "D:/footage" --out bare_out
"""

from __future__ import annotations

import argparse
import csv
import json
import shutil
import statistics
import subprocess
import sys
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Optional

import audit_footage as audit


def read_header(ffprobe: str, path: Path, timeout: int) -> dict:
    """Return the duration and creation_time tag of one file, from the container header only."""
    cmd = [ffprobe, "-v", "error", "-show_entries", "format=duration:format_tags=creation_time",
           "-of", "json", str(path)]
    try:
        run = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        data = json.loads(run.stdout or "{}")
    except (subprocess.TimeoutExpired, OSError, json.JSONDecodeError):
        return {"duration": None, "created": None}
    fmt = data.get("format") or {}
    created: Optional[datetime] = None
    raw = (fmt.get("tags") or {}).get("creation_time")
    if raw:
        try:
            created = datetime.fromisoformat(raw.replace("Z", "+00:00"))
            if created.tzinfo is None:
                created = created.replace(tzinfo=timezone.utc)
        except ValueError:
            created = None
    return {"duration": audit.to_float(fmt.get("duration")), "created": created}


def share_ascending(values: list) -> Optional[float]:
    """Fraction of consecutive pairs that increase. 1.0 means the two orders agree perfectly."""
    pairs = [(a, b) for a, b in zip(values, values[1:]) if a is not None and b is not None]
    if not pairs:
        return None
    return sum(1 for a, b in pairs if b >= a) / len(pairs)


def describe_group(code: str, day, items: list[dict]) -> list[str]:
    """Build the report lines for one camera folder on one date folder."""
    items = sorted(items, key=lambda r: r["digits"])
    total_hours = sum(r["duration"] or 0 for r in items) / 3600
    durations = [r["duration"] for r in items if r["duration"]]
    lines = [f"{code}  {day}  files: {len(items)}  hours: {total_hours:.2f}  "
             f"median length: {statistics.median(durations) / 60:.1f} min" if durations
             else f"{code}  {day}  files: {len(items)}  durations unreadable"]
    numbers = [int(r["digits"]) for r in items]
    lines.append(f"  digits: length {len(items[0]['digits'])}, smallest {min(numbers)}, largest {max(numbers)}")
    steps = [b - a for a, b in zip(numbers, numbers[1:]) if b > a]
    if steps and durations:
        lines.append(f"  median step between consecutive numbers: {statistics.median(steps)}, "
                     f"median file length in seconds: {statistics.median(durations):.0f}")
    created = [r["created"] for r in items]
    present = [c for c in created if c is not None]
    lines.append(f"  creation_time present on {len(present)} of {len(items)} files")
    if present:
        first, last = min(present), max(present)
        lines.append(f"  creation_time range (UTC): {first:%Y-%m-%d %H:%M:%S} to {last:%Y-%m-%d %H:%M:%S}")
        lines.append(f"  name order agrees with creation_time order in "
                     f"{100 * (share_ascending(created) or 0):.0f}% of consecutive pairs")
        for hours in (0, 5):
            local = [(c + timedelta(hours=hours)).date() for c in present]
            agree = sum(1 for d in local if d == day) / len(local)
            lines.append(f"  creation_time shifted by +{hours} h matches the date folder for {100 * agree:.0f}% of files")
    else:
        lines.append("  no creation_time tag, so only the name order and the durations can place these files")
    lines.append("")
    return lines


def main() -> int:
    parser = argparse.ArgumentParser(description="Read-only check of digit-only video names.")
    parser.add_argument("root", type=Path, help="Folder that contains the camera folders.")
    parser.add_argument("--out", type=Path, default=Path("bare_out"), help="Output folder.")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--timeout", type=int, default=60)
    parser.add_argument("--extensions", default=audit.DEFAULT_EXTENSIONS)
    parser.add_argument("--skip-dirs", default="Player")
    args = parser.parse_args()

    if not args.root.is_dir():
        print(f"Folder not found: {args.root}", file=sys.stderr)
        return 1
    if audit.refuse_if_inside(args.root, args.out):
        print("Refusing to run: the output folder is inside the footage folder. "
              "Choose an --out folder somewhere else so the original footage is never touched.", file=sys.stderr)
        return 1
    ffprobe = shutil.which("ffprobe")
    if not ffprobe:
        print("ffprobe was not found. Install ffmpeg and try again.", file=sys.stderr)
        return 1

    extensions = {e.strip().lower() for e in args.extensions.split(",") if e.strip()}
    skip_dirs = {d.strip().lower() for d in args.skip_dirs.split(",") if d.strip()}
    before = audit.snapshot_tree(args.root)
    print("Listing files, no content is read.", file=sys.stderr)
    recs, _, _, zips = audit.collect(args.root, extensions, skip_dirs)
    folder_codes = audit.assign_folder_codes(recs, zips)
    bare = [r for r in recs if r.digits and r.start is None]
    if not bare:
        print("No digit-only names were found.", file=sys.stderr)
        return 0
    print(f"Reading headers of {len(bare)} files with ffprobe.", file=sys.stderr)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        headers = list(pool.map(lambda r: read_header(ffprobe, r.path, args.timeout), bare))

    rows = []
    groups: dict[tuple, list[dict]] = defaultdict(list)
    for rec, head in zip(bare, headers):
        row = {"code": folder_codes.get(rec.top_folder, "?"), "day": rec.folder_date, "digits": rec.digits,
               "duration": head["duration"], "created": head["created"]}
        rows.append(row)
        groups[(row["code"], row["day"])].append(row)

    lines = ["Parallax digit-only name inspection", "",
             f"Files with digit-only names: {len(bare)}", ""]
    for (code, day), items in sorted(groups.items(), key=lambda kv: (kv[0][0], str(kv[0][1]))):
        lines += describe_group(code, day, items)
    lines += ["How to read this",
              "If creation_time is present and agrees with the date folder, it gives the start time directly.",
              "If it is missing, the name order plus cumulative durations can place the files inside the day.",
              "If the median step between numbers is close to the median file length, the digits count time.", ""]
    after = audit.snapshot_tree(args.root)
    lines += audit.integrity_lines(before, after)
    summary = "\n".join(lines) + "\n"

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "summary_bare_names.txt").write_text(summary, encoding="utf-8")
    with open(args.out / "bare_names.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["folder_code", "date_folder", "digits", "duration_s", "creation_time_utc"])
        for row in rows:
            writer.writerow([row["code"], row["day"], row["digits"],
                             "" if row["duration"] is None else f"{row['duration']:.2f}",
                             "" if row["created"] is None else row["created"].isoformat()])
    print(summary)
    print(f"Files written to {args.out}: summary_bare_names.txt (safe to paste) and bare_names.csv.",
          file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
