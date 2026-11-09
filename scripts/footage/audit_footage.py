#!/usr/bin/env python3
"""Metadata audit of raw CCTV footage for Parallax.

This script reads only file names, file sizes and container headers. It never opens a JPG
snapshot, never decodes a video frame and never writes an image anywhere, so no face or any
other picture content is touched. The ffprobe calls read stream headers and packet flags, which
are bookkeeping fields and not pixels.

The summary it prints uses anonymous camera codes (C01, C02, and so on) and contains no file
paths or file names. The mapping from codes back to real camera names is written to
private_mapping.json, which should stay on the workstation and should not be shared.

Usage:
    python audit_footage.py "D:/path/to/the_folder_that_contains_the_camera_folders" --out audit_out

Requirements: Python 3.9 or newer and, for header details, ffprobe on the PATH (it ships with
ffmpeg). Without ffprobe the script still runs from file names and sizes alone.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import re
import shutil
import statistics
import subprocess
import sys
import zipfile
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Optional

NAME_RE = re.compile(r"^(?P<label>.*?)_(?P<start>\d{14})(?:_(?P<end>\d{14}))?", re.ASCII)
STAMP_FORMAT = "%Y%m%d%H%M%S"
DEFAULT_EXTENSIONS = ".mp4,.mkv,.avi,.mov,.ts"


@dataclass
class Rec:
    """One video file and everything we learn about it without looking at its pictures."""

    path: Path
    top_folder: str
    label: str
    start: Optional[datetime]
    name_end: Optional[datetime]
    size: int
    ext: str
    ok: bool = False
    error_kind: str = ""
    error_raw: str = ""
    duration: Optional[float] = None
    codec: str = ""
    width: int = 0
    height: int = 0
    fps: Optional[float] = None
    vfr: bool = False
    bitrate: Optional[float] = None
    nb_frames: Optional[int] = None
    gop_median: Optional[float] = None
    gop_max: Optional[float] = None
    gop_sampled: bool = False
    shape: str = ""
    camera: str = ""
    digits: str = ""
    folder_date: Optional[date] = None


def name_shape(stem: str) -> str:
    """Describe a file name by its structure only: letters become a and digits become 9."""
    text = re.sub(r"\d+", lambda m: "9" * len(m.group()), stem)
    return re.sub(r"[^\W\d_]+", "a", text)


def assign_folder_codes(recs: list["Rec"], zips: list[dict]) -> dict[str, str]:
    tops = sorted({r.top_folder for r in recs} | {z["top"] for z in zips}, key=natural_key)
    return {top: ("F00" if top == "" else f"F{i:02d}") for i, top in enumerate(tops, start=1)}


def peek_zip(path: Path) -> dict:
    """Read only the index of a zip file. Nothing is extracted or decompressed."""
    try:
        with zipfile.ZipFile(path) as archive:
            infos = [i for i in archive.infolist() if not i.is_dir()]
    except (zipfile.BadZipFile, OSError, NotImplementedError):
        return {"error": True, "entries": 0, "kinds": Counter(), "bytes": 0}
    kinds = Counter(Path(i.filename).suffix.lower() or "(none)" for i in infos)
    return {"error": False, "entries": len(infos), "kinds": kinds, "bytes": sum(i.file_size for i in infos)}


def parse_stamp(text: str) -> Optional[datetime]:
    return parse_with(text, STAMP_FORMAT)


def parse_with(text: str, fmt: str) -> Optional[datetime]:
    try:
        return datetime.strptime(text, fmt)
    except ValueError:
        return None


DAY_FIRST_FOLDER = re.compile(r"(\d{2})-(\d{2})-(\d{4})")
YEAR_FIRST_FOLDER = re.compile(r"(\d{4})-(\d{2})-(\d{2})")
DIGIT_FORMATS = [("year month day hour minute second", "%Y%m%d%H%M%S"),
                 ("day month year hour minute second", "%d%m%Y%H%M%S"),
                 ("month day year hour minute second", "%m%d%Y%H%M%S")]


def folder_date(parts) -> Optional[date]:
    """Date taken from the nearest parent folder named like 17-09-2026 or 2026-09-17."""
    for part in reversed(list(parts)):
        text = part.strip()
        for pattern, order in ((DAY_FIRST_FOLDER, "dmy"), (YEAR_FIRST_FOLDER, "ymd")):
            match = pattern.fullmatch(text)
            if match:
                a, b, c = (int(g) for g in match.groups())
                day, month, year = (a, b, c) if order == "dmy" else (c, b, a)
                try:
                    return date(year, month, day)
                except ValueError:
                    continue
    return None


def digit_candidates(length: int) -> list[tuple[str, int, str]]:
    """Ways a name made only of digits could encode a start time."""
    places = [(0, "extra digits after")] if length == 14 else [(0, "extra digits after"), (length - 14, "extra digits before")]
    return [(f"{label}, {where}", offset, fmt) for label, fmt in DIGIT_FORMATS for offset, where in places]


def resolve_bare_digits(recs: list["Rec"], folder_codes: dict[str, str]) -> list[str]:
    """Choose, per folder, the digit layout that agrees with the date folder each file sits in."""
    groups: dict[tuple, list] = defaultdict(list)
    for rec in recs:
        if rec.digits and rec.start is None:
            groups[(rec.top_folder, len(rec.digits))].append(rec)
    notes: list[str] = []
    for (top, length), items in sorted(groups.items(), key=lambda kv: (natural_key(kv[0][0]), kv[0][1])):
        code = folder_codes.get(top, "?")
        known = sum(1 for r in items if r.folder_date)
        best = None
        for label, offset, fmt in digit_candidates(length):
            agree = valid = 0
            for rec in items:
                when = parse_with(rec.digits[offset:offset + 14], fmt)
                if when is None:
                    continue
                valid += 1
                if rec.folder_date and when.date() == rec.folder_date and 5 <= when.hour < 22:
                    agree += 1
            if best is None or (agree, valid) > best[0]:
                best = ((agree, valid), label, offset, fmt)
        (agree, valid), label, offset, fmt = best
        accepted = agree / known >= 0.9 if known else valid / len(items) >= 0.95
        first, last = min(r.digits for r in items), max(r.digits for r in items)
        if accepted:
            for rec in items:
                rec.start = parse_with(rec.digits[offset:offset + 14], fmt)
            notes.append(f"{code}: {len(items)} names of {length} digits read as {label}; "
                         f"{agree} of {known} match the date folder they sit in")
        else:
            notes.append(f"{code}: {len(items)} names of {length} digits could not be matched to a layout "
                         f"(best: {label}, {agree} of {known} agree). First and last digits seen: {first} and {last}")
    return notes


def natural_key(text: str) -> list:
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", text)]


def to_float(text) -> Optional[float]:
    try:
        return float(text)
    except (TypeError, ValueError):
        return None


def parse_rate(text) -> Optional[float]:
    if not text or text in ("0/0", "N/A"):
        return None
    if "/" in text:
        num, _, den = text.partition("/")
        n, d = to_float(num), to_float(den)
        if n is None or not d:
            return None
        return n / d
    return to_float(text)


def percentile(values: list[float], p: float) -> float:
    ordered = sorted(values)
    if not ordered:
        return float("nan")
    index = (len(ordered) - 1) * p
    low, high = int(index), min(int(index) + 1, len(ordered) - 1)
    return ordered[low] + (ordered[high] - ordered[low]) * (index - low)


def snapshot_tree(root: Path) -> dict[str, tuple[int, int]]:
    """Record the size and modification time of every file under root, without opening any file."""
    state: dict[str, tuple[int, int]] = {}
    for folder, _, names in os.walk(root):
        for name in names:
            full = os.path.join(folder, name)
            try:
                info = os.stat(full)
            except OSError:
                continue
            state[full] = (info.st_size, info.st_mtime_ns)
    return state


def integrity_lines(before: dict[str, tuple[int, int]], after: dict[str, tuple[int, int]]) -> list[str]:
    """Compare two snapshots and describe any file that was added, removed, resized or modified."""
    added = sorted(set(after) - set(before))
    removed = sorted(set(before) - set(after))
    changed = sorted(p for p in set(before) & set(after) if before[p] != after[p])
    lines = ["Integrity check of the footage folder (size and modification time, before versus after)"]
    lines.append(f"  files checked: {len(before)}, added: {len(added)}, removed: {len(removed)}, changed: {len(changed)}")
    if added or removed or changed:
        lines.append("  WARNING: the footage folder changed while this script ran. Another program may be writing there.")
    else:
        lines.append("  Result: no file in the footage folder was added, removed or modified.")
    lines.append("")
    return lines


def refuse_if_inside(root: Path, out: Path) -> bool:
    """Return True when the output folder lies inside the footage folder, which must never happen."""
    root_resolved = root.resolve()
    out_resolved = out.resolve()
    return out_resolved == root_resolved or root_resolved in out_resolved.parents


def collect(root: Path, extensions: set[str], skip_dirs: set[str]):
    """Walk the folder once, sorting files into videos, other types and skipped folders."""
    recs: list[Rec] = []
    other: Counter = Counter()
    skipped: Counter = Counter()
    zips: list[dict] = []
    for path in root.rglob("*"):
        try:
            if not path.is_file():
                continue
        except OSError:
            continue
        rel = path.relative_to(root)
        ext = path.suffix.lower() or "(none)"
        if any(part.lower() in skip_dirs for part in rel.parts[:-1]):
            skipped[ext] += 1
            continue
        if ext == ".zip":
            info = peek_zip(path)
            info["top"] = rel.parts[0] if len(rel.parts) > 1 else ""
            zips.append(info)
        if ext not in extensions:
            other[ext] += 1
            continue
        stem = path.stem
        match = NAME_RE.match(stem)
        bare = stem.isdigit() and len(stem) in (14, 17)
        if bare:
            label, start, name_end = "", None, None
        elif match:
            label = match.group("label")
            start = parse_stamp(match.group("start"))
            name_end = parse_stamp(match.group("end")) if match.group("end") else None
        else:
            label, start, name_end = stem, None, None
        try:
            size = path.stat().st_size
        except OSError:
            size = 0
        top = rel.parts[0] if len(rel.parts) > 1 else ""
        rec = Rec(path, top, label, start, name_end, size, ext)
        rec.shape = name_shape(path.stem)
        rec.camera = top or label
        rec.digits = stem if bare else ""
        rec.folder_date = folder_date(rel.parts[:-1])
        recs.append(rec)
    return recs, other, skipped, zips


def probe_file(ffprobe: str, path: Path, timeout: int) -> dict:
    """Read the container header only. No frame is decoded."""
    entries = ("stream=codec_name,width,height,avg_frame_rate,r_frame_rate,bit_rate,nb_frames"
               ":format=duration,bit_rate")
    cmd = [ffprobe, "-v", "error", "-select_streams", "v:0", "-show_entries", entries,
           "-of", "json", str(path)]
    try:
        run = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        return {"error_kind": "timeout", "error_raw": "timeout"}
    except OSError as exc:
        return {"error_kind": "ffprobe_failed_to_start", "error_raw": str(exc)}
    if run.returncode != 0:
        return {"error_kind": "unreadable_header", "error_raw": run.stderr.strip()[-300:]}
    try:
        data = json.loads(run.stdout or "{}")
    except json.JSONDecodeError:
        return {"error_kind": "unreadable_header", "error_raw": "invalid json"}
    streams = data.get("streams") or []
    if not streams:
        return {"error_kind": "no_video_stream", "error_raw": run.stderr.strip()[-300:]}
    stream, fmt = streams[0], data.get("format") or {}
    duration = to_float(fmt.get("duration"))
    if not duration or duration <= 0:
        return {"error_kind": "no_duration", "error_raw": run.stderr.strip()[-300:]}
    avg, raw = parse_rate(stream.get("avg_frame_rate")), parse_rate(stream.get("r_frame_rate"))
    vfr = bool(avg and raw and abs(avg - raw) / raw > 0.01)
    nb = stream.get("nb_frames")
    return {
        "duration": duration,
        "codec": stream.get("codec_name") or "",
        "width": int(stream.get("width") or 0),
        "height": int(stream.get("height") or 0),
        "fps": avg or raw,
        "vfr": vfr,
        "bitrate": to_float(stream.get("bit_rate")) or to_float(fmt.get("bit_rate")),
        "nb_frames": int(nb) if nb and str(nb).isdigit() else None,
    }


def keyframe_stats(ffprobe: str, path: Path, seconds: int, timeout: int):
    """Median and maximum spacing of keyframes in the first seconds, read from packet flags."""
    cmd = [ffprobe, "-v", "error", "-select_streams", "v:0", "-show_entries", "packet=pts_time,flags",
           "-read_intervals", f"%+{seconds}", "-of", "csv=p=0", str(path)]
    try:
        run = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    except (subprocess.TimeoutExpired, OSError):
        return None
    if run.returncode != 0:
        return None
    times = []
    for line in run.stdout.splitlines():
        parts = line.strip().split(",")
        if len(parts) < 2:
            continue
        stamp = to_float(parts[0])
        if stamp is not None and "K" in parts[1]:
            times.append(stamp)
    times.sort()
    if len(times) < 2:
        return None
    spacing = [b - a for a, b in zip(times, times[1:])]
    return statistics.median(spacing), max(spacing)


def apply_probe(rec: Rec, info: dict) -> None:
    if "error_kind" in info:
        rec.error_kind, rec.error_raw = info["error_kind"], info.get("error_raw", "")
        return
    rec.ok = True
    for key in ("duration", "codec", "width", "height", "fps", "vfr", "bitrate", "nb_frames"):
        setattr(rec, key, info[key])


def run_probes(recs: list[Rec], ffprobe: str, workers: int, timeout: int) -> None:
    total = len(recs)

    def work(rec: Rec):
        return rec, probe_file(ffprobe, rec.path, timeout)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        for done, (rec, info) in enumerate(pool.map(work, recs), start=1):
            apply_probe(rec, info)
            if done % 50 == 0 or done == total:
                print(f"probed {done} of {total} files", file=sys.stderr)


def sample_keyframes(by_code: dict[str, list[Rec]], ffprobe: str, files_per_camera: int,
                     seconds: int, timeout: int) -> None:
    for recs in by_code.values():
        good = sorted((r for r in recs if r.ok), key=lambda r: r.start)
        if not good or files_per_camera <= 0:
            continue
        step = max(1, len(good) // files_per_camera)
        for rec in good[step // 2::step][:files_per_camera]:
            rec.gop_sampled = True
            stats = keyframe_stats(ffprobe, rec.path, seconds, timeout)
            if stats:
                rec.gop_median, rec.gop_max = stats


def effective_end(rec: Rec, fallback_seconds: float) -> datetime:
    if rec.duration:
        return rec.start + timedelta(seconds=rec.duration)
    if rec.name_end and rec.name_end > rec.start:
        return rec.name_end
    return rec.start + timedelta(seconds=fallback_seconds)


def median_spacing(groups: dict) -> float:
    spacing = []
    for files in groups.values():
        ordered = sorted(files, key=lambda r: r.start)
        spacing += [(b.start - a.start).total_seconds() for a, b in zip(ordered, ordered[1:])
                    if 0 < (b.start - a.start).total_seconds() < 7200]
    return statistics.median(spacing) if spacing else 2100.0


def table(header: list[str], rows: list[list]) -> str:
    cells = [header] + [[str(c) for c in row] for row in rows]
    widths = [max(len(str(row[i])) for row in cells) for i in range(len(header))]
    return "\n".join("  ".join(str(c).ljust(w) for c, w in zip(row, widths)).rstrip() for row in cells)


def hhmm(value: datetime) -> str:
    return value.strftime("%H%M")


def folder_lines(recs: list[Rec], zips: list[dict], folder_codes: dict[str, str], probing: bool) -> list[str]:
    """Per top-level folder totals, file name shapes and zip contents, all under anonymous codes."""
    lines: list[str] = []
    ordered = sorted(folder_codes.items(), key=lambda kv: kv[1])
    if probing:
        good = [r for r in recs if r.ok]
        lines.append(f"Readable video including files whose names do not parse: "
                     f"{sum(r.duration for r in good) / 3600:.1f} camera-hours, "
                     f"{sum(r.size for r in recs) / 1e9:.0f} GB in {len(recs)} files")
        lines.append("")
    lines.append("Per top-level folder (anonymous codes)")
    rows = []
    for top, code in ordered:
        mine = [r for r in recs if r.top_folder == top]
        parsed = sum(1 for r in mine if r.start)
        hours = sum(r.duration for r in mine if r.ok) / 3600
        rows.append([code, len(mine), parsed, len(mine) - parsed, f"{sum(r.size for r in mine) / 1e9:.0f}",
                     f"{hours:.1f}" if probing else "n/a", sum(1 for z in zips if z["top"] == top)])
    lines.append(table(["folder", "videos", "name parsed", "name not parsed", "GB", "hours", "zips"], rows))
    lines.append("")
    lines.append("File name shapes by folder (letters become a, digits become 9)")
    for top, code in ordered:
        shapes = Counter((r.shape, r.ext) for r in recs if r.top_folder == top)
        for (shape, ext), count in shapes.most_common(4):
            lines.append(f"{code}  {count} files  {shape}{ext}")
    if zips:
        lines.append("")
        lines.append("Zip archives (index read only, nothing extracted)")
        for info in zips:
            code = folder_codes.get(info["top"], "?")
            if info["error"]:
                lines.append(f"{code}  unreadable zip")
                continue
            kinds = ", ".join(f"{k} {v}" for k, v in info["kinds"].most_common(4))
            lines.append(f"{code}  {info['entries']} entries ({kinds}), {info['bytes'] / 1e9:.1f} GB uncompressed")
    return lines


def build_summary(recs, unparsed, other, skipped, codes, groups, fallback, probing, args, extra,
                  folder_codes) -> str:
    out: list[str] = []
    valid = [r for r in recs if r.start]
    dates = sorted({r.start.date() for r in valid})
    code_list = sorted(codes.values())
    ok = [r for r in valid if r.ok]

    out.append("Parallax footage metadata audit")
    out.append(f"Header probing: {'on' if probing else 'off (names and sizes only)'}")
    out.append("")
    out.append("Overview")
    out.append(f"Video files found: {len(recs)} ({len(unparsed)} with names that do not parse)")
    out.append("Other files by type: " + (", ".join(f"{k} {v}" for k, v in sorted(other.items())) or "none"))
    if skipped:
        out.append("Files in skipped folders by type: " + ", ".join(f"{k} {v}" for k, v in sorted(skipped.items())))
    out.append(f"Cameras: {len(code_list)}")
    out.append("Dates: " + ", ".join(d.strftime("%a %d %b %Y") for d in dates))
    total_bytes = sum(r.size for r in valid)
    out.append(f"Total video size: {total_bytes / 1e12:.2f} TB")
    if probing:
        hours = sum(r.duration for r in ok) / 3600
        out.append(f"Readable video: {hours:.1f} camera-hours in {len(ok)} files")
        bad = [r for r in valid if not r.ok]
        est = sum(effective_end(r, fallback) .timestamp() - r.start.timestamp() for r in bad) / 3600
        out.append(f"Unreadable or incomplete files: {len(bad)} (about {est:.1f} camera-hours estimated from names)")
        if bad:
            out.append("Reasons: " + ", ".join(f"{k} {v}" for k, v in Counter(r.error_kind for r in bad).items()))
        if ok:
            mins = [r.duration / 60 for r in ok]
            out.append("File length in minutes: min %.1f, 5th percentile %.1f, median %.1f, 95th percentile %.1f, max %.1f"
                       % (min(mins), percentile(mins, .05), statistics.median(mins), percentile(mins, .95), max(mins)))
            sizes = [r.size / 1e9 for r in ok]
            out.append("File size in GB: min %.2f, median %.2f, max %.2f" % (min(sizes), statistics.median(sizes), max(sizes)))
            rates = [r.size * 8 / r.duration / 1e6 for r in ok]
            out.append("Average bitrate in Mbps: min %.2f, median %.2f, max %.2f" % (min(rates), statistics.median(rates), max(rates)))
            offsets = [(r.name_end - (r.start + timedelta(seconds=r.duration))).total_seconds()
                       for r in ok if r.name_end]
            if offsets:
                off = sum(1 for o in offsets if abs(o) > 5)
                out.append(f"Second timestamp in the name versus start plus real length: {len(offsets)} compared, "
                           f"{off} differ by more than 5 s, median difference {statistics.median(offsets):.1f} s")
            else:
                out.append("File names carry no second timestamp, so end times come from the file headers.")
            formats = Counter((r.codec, f"{r.width}x{r.height}", round(r.fps or 0, 2)) for r in ok)
            out.append("Formats (codec, size, frames per second): " +
                       "; ".join(f"{c} {s} {f} fps x{n}" for (c, s, f), n in formats.most_common()))
            out.append(f"Files whose frame rate is not constant: {sum(1 for r in ok if r.vfr)}")
            sampled = [r for r in ok if r.gop_sampled]
            measured = [r for r in sampled if r.gop_median is not None]
            if sampled:
                if measured:
                    out.append("Keyframe spacing in seconds over %d sampled files: median %.2f, worst %.2f; "
                               "not measurable in %d files" % (len(sampled), statistics.median(r.gop_median for r in measured),
                                                              max(r.gop_max for r in measured), len(sampled) - len(measured)))
                else:
                    out.append(f"Keyframe spacing: not measurable in any of {len(sampled)} sampled files")
    seen = Counter((r.camera, r.start) for r in valid)
    dup_days = sorted({f"{codes[camera]} {start.strftime('%a%d')}" for (camera, start), v in seen.items() if v > 1})
    out.append(f"Duplicate camera and start time pairs: {sum(1 for v in seen.values() if v > 1)}"
               + (" on " + ", ".join(dup_days) if dup_days else ""))
    missing = [f"{c} {d.strftime('%a%d')}" for d in dates for c in code_list if (c, d) not in groups]
    out.append(f"Camera-days with no files: {len(missing)}" + (" (" + ", ".join(missing[:40]) + ")" if missing else ""))
    out.append("")
    out.extend(extra)
    out.append("")

    out.append("Per camera (each camera is one top-level folder)")
    rows = []
    for camera, code in sorted(codes.items(), key=lambda kv: kv[1]):
        mine = [r for r in valid if r.camera == camera]
        good = [r for r in mine if r.ok]
        gops = [r.gop_median for r in good if r.gop_median is not None]
        rates = [r.size * 8 / r.duration / 1e6 for r in good]
        formats = Counter(f"{r.codec} {r.width}x{r.height} {round(r.fps or 0)}fps" for r in good)
        main_format = "n/a"
        if formats:
            main_format = formats.most_common(1)[0][0] + (f" and {len(formats) - 1} more" if len(formats) > 1 else "")
        rows.append([code, len(mine), f"{sum(r.duration for r in good) / 3600:.1f}" if probing else "n/a",
                     f"{sum(r.size for r in mine) / 1e9:.0f}",
                     f"{statistics.median(r.duration for r in good) / 60:.1f}" if good else "n/a",
                     sum(1 for r in good if r.duration < 300),
                     f"{statistics.median(rates):.2f}" if rates else "n/a",
                     f"{statistics.median(gops):.2f}" if gops else "n/a", main_format])
    out.append(table(["camera", "files", "hours", "GB", "median file min", "files under 5 min", "Mbps",
                      "keyframe s", "main format"], rows))
    out.append("")

    header = ["camera"] + [d.strftime("%a%d") for d in dates]
    grid_hours, grid_span, grid_gap = [], [], []
    for code in code_list:
        h_row, s_row, g_row = [code], [code], [code]
        for d in dates:
            files = groups.get((code, d))
            if not files:
                h_row.append("."), s_row.append("."), g_row.append(".")
                continue
            files = sorted(files, key=lambda r: r.start)
            ends = [effective_end(r, fallback) for r in files]
            h_row.append(f"{sum(r.duration for r in files if r.ok) / 3600:.1f}" if probing else f"{len(files)}f")
            s_row.append(f"{hhmm(files[0].start)}-{hhmm(max(ends))}")
            gap_total, gap_count, overlaps = 0.0, 0, 0
            for prev_end, nxt in zip(ends, files[1:]):
                gap = (nxt.start - prev_end).total_seconds()
                if gap > args.gap_tolerance:
                    gap_total, gap_count = gap_total + gap, gap_count + 1
                elif gap < -args.gap_tolerance:
                    overlaps += 1
            g_row.append(f"{gap_total / 60:.0f}/{gap_count}" + (f" o{overlaps}" if overlaps else ""))
        grid_hours.append(h_row), grid_span.append(s_row), grid_gap.append(g_row)
    out.append("Hours of readable video per camera per day" if probing else "Number of files per camera per day")
    out.append(table(header, grid_hours))
    out.append("")
    out.append("First file start and last file end per camera per day (hhmm)")
    out.append(table(header, grid_span))
    out.append("")
    out.append("Missing minutes inside the recording span, then number of gaps, per camera per day "
               "(o followed by a number means that many overlapping file pairs)")
    out.append(table(header, grid_gap))
    return "\n".join(out) + "\n"


def write_outputs(out_dir: Path, summary: str, recs: list[Rec], codes: dict[str, str],
                  folder_codes: dict[str, str]) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "summary.txt").write_text(summary, encoding="utf-8")
    with open(out_dir / "files.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["camera_code", "date", "start", "duration_s", "size_bytes", "codec", "width",
                         "height", "fps", "bitrate_bps", "nb_frames", "variable_frame_rate", "readable",
                         "error_kind"])
        for r in sorted((x for x in recs if x.start), key=lambda x: (codes[x.camera], x.start)):
            writer.writerow([codes[r.camera], r.start.date().isoformat(), r.start.isoformat(),
                             r.duration or "", r.size, r.codec, r.width, r.height,
                             round(r.fps, 3) if r.fps else "", r.bitrate or "", r.nb_frames or "",
                             int(r.vfr), int(r.ok), r.error_kind])
    private = {
        "camera_codes": codes,
        "folder_codes": folder_codes,
        "top_folders_by_camera": {camera: sorted({r.top_folder for r in recs if r.camera == camera}) for camera in codes},
        "problem_files": [{"code": folder_codes.get(r.top_folder, "unparsed"), "path": str(r.path), "error": r.error_raw or r.error_kind}
                          for r in recs if (not r.ok and r.error_kind) or not r.start],
    }
    (out_dir / "private_mapping.json").write_text(json.dumps(private, indent=2), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description="Metadata audit of raw footage. Never reads picture content.")
    parser.add_argument("root", type=Path, help="Folder that contains the camera folders.")
    parser.add_argument("--out", type=Path, default=Path("audit_out"), help="Output folder.")
    parser.add_argument("--workers", type=int, default=4, help="Parallel ffprobe calls.")
    parser.add_argument("--timeout", type=int, default=60, help="Seconds allowed per ffprobe call.")
    parser.add_argument("--gop-files", type=int, default=2, help="Files per camera sampled for keyframe spacing.")
    parser.add_argument("--gop-seconds", type=int, default=120, help="Seconds read per sampled file.")
    parser.add_argument("--gap-tolerance", type=float, default=10.0, help="Seconds of gap treated as continuous.")
    parser.add_argument("--extensions", default=DEFAULT_EXTENSIONS, help="Comma separated video extensions.")
    parser.add_argument("--skip-dirs", default="Player", help="Comma separated folder names to ignore.")
    parser.add_argument("--no-probe", action="store_true", help="Use names and sizes only.")
    args = parser.parse_args()

    if not args.root.is_dir():
        print(f"Folder not found: {args.root}", file=sys.stderr)
        return 1
    if refuse_if_inside(args.root, args.out):
        print("Refusing to run: the output folder is inside the footage folder. "
              "Choose an --out folder somewhere else so the original footage is never touched.", file=sys.stderr)
        return 1
    extensions = {e.strip().lower() for e in args.extensions.split(",") if e.strip()}
    skip_dirs = {d.strip().lower() for d in args.skip_dirs.split(",") if d.strip()}

    before = snapshot_tree(args.root)
    print("Listing files, no content is read.", file=sys.stderr)
    recs, other, skipped, zips = collect(args.root, extensions, skip_dirs)
    if not recs:
        print("No video files were found.", file=sys.stderr)
        return 1
    folder_codes = assign_folder_codes(recs, zips)
    digit_notes = resolve_bare_digits(recs, folder_codes)
    unparsed = [r for r in recs if not r.start]
    valid = [r for r in recs if r.start]

    ffprobe = None if args.no_probe else shutil.which("ffprobe")
    probing = ffprobe is not None
    if not args.no_probe and not probing:
        print("ffprobe was not found on the PATH, so only names and sizes will be used. "
              "Install ffmpeg to get durations, formats and keyframe spacing.", file=sys.stderr)

    cameras = sorted({r.camera for r in valid}, key=natural_key)
    codes = {camera: folder_codes.get(camera) or f"R{i:02d}" for i, camera in enumerate(cameras, start=1)}
    by_code: dict[str, list[Rec]] = defaultdict(list)
    groups: dict[tuple, list[Rec]] = defaultdict(list)
    for r in valid:
        by_code[codes[r.camera]].append(r)
        groups[(codes[r.camera], r.start.date())].append(r)

    if probing:
        run_probes(recs, ffprobe, args.workers, args.timeout)
        sample_keyframes(by_code, ffprobe, args.gop_files, args.gop_seconds, args.timeout)
    fallback = median_spacing(groups)

    extra = (["Names made only of digits"] + digit_notes + [""] if digit_notes else []) + \
        folder_lines(recs, zips, folder_codes, probing)
    summary = build_summary(recs, unparsed, other, skipped, codes, groups, fallback, probing, args, extra,
                            folder_codes)
    after = snapshot_tree(args.root)
    summary = summary.rstrip("\n") + "\n\n" + "\n".join(integrity_lines(before, after))
    write_outputs(args.out, summary, recs, codes, folder_codes)
    print(summary)
    print(f"Files written to {args.out}: summary.txt (safe to paste), files.csv (metadata only), "
          f"private_mapping.json (keep local).", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
