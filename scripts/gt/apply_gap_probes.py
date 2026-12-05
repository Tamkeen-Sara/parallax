"""Narrow usable_ranges in files.csv to the stretches that passed probe_gaps.py.

    python scripts/gt/apply_gap_probes.py

A stretch is a run of consecutive good probes, from the first probe's start to the last probe's end. Files with
no good probe become class unusable. Files that were not probed are left as they are.
"""
from __future__ import annotations
import csv, json, sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
INV, PROBES, WIN, GOOD = ROOT / "runs/gt/inventory/files.csv", ROOT / "runs/gt/inventory/gap_probes.csv", 20.0, 0.9

probes = defaultdict(list)
for r in csv.DictReader(open(PROBES)):
    probes[r["video_id"]].append((float(r["offset_s"]), float(r["coverage"])))
rows = list(csv.DictReader(open(INV)))
changed = unusable = 0
for r in rows:
    p = sorted(probes.get(r["video_id"], []))
    if not p:
        continue
    ranges, run = [], None
    for off, cov in p:
        if cov >= GOOD:
            run = [run[0] if run else off, off + WIN]
        elif run:
            ranges.append(run); run = None
    if run:
        ranges.append(run)
    ranges = [[round(a, 1), round(b, 1)] for a, b in ranges if b - a >= 60]
    r["usable_ranges"] = json.dumps(ranges)
    r["note"] = (r.get("note") or "") + " | narrowed by gap probes"
    if not ranges:
        r["class"] = "unusable"; unusable += 1
    changed += 1
with open(INV, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader(); w.writerows(rows)
print(f"narrowed {changed} files, {unusable} now unusable")
