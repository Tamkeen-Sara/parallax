"""Quick inventory of the campus footage (docs/gt/BUILD_SPEC.md, task T3).

File names, camera codes and start times come from the repository's footage index, which uses the same F01 to F10 rule
as scripts/footage/audit_footage.py. This module adds a keyframe scan in the spirit of prescreen_footage.py: only
keyframes are decoded, each is shrunk to a small grey picture, and numbers are kept, never pictures. From the
keyframes it measures how much of each file is frozen or black and which time ranges are usable.

The footage is opened read only. A snapshot of the folder is taken before and after and any change is reported.
"""

from __future__ import annotations

import csv
import json
import os
import re
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Callable, Optional

import numpy as np

from parallax.core.footage import compare_snapshots, snapshot_tree
from parallax.pipelines.data.footage_index import STAMP_FORMAT, STAMPED_RE, build_footage_index, load_clock_offsets, read_index
from parallax.pipelines.gt.common import CAMPUS_TZ, Range, merge_ranges, parse_when, ranges_to_text, safe_output, subtract_ranges, write_csv

SCAN_WIDTH, SCAN_HEIGHT = 320, 180
FROZEN_DIFF = 0.6    # mean grey level change between keyframes below this means the picture did not change
BLACK_LEVEL = 16.0   # mean grey level below this means a black picture
LONG_STRETCH_S = 60.0
UNUSABLE_FRACTION = 0.95
ROOMS_CSV = "configs/timetable/seecs_rooms.csv"

FILE_COLUMNS = ["camera", "room", "date", "start", "end", "duration_s", "frame_rate", "width", "height", "size_bytes", "decodable",
                "frozen_fraction", "black_fraction", "class", "usable_ranges", "mean_brightness", "median_change", "keyframes",
                "start_iso", "end_iso", "video_id", "rel_path", "note"]
COVERAGE_COLUMNS = ["camera", "date", "hour", "usable_minutes"]


@dataclass
class Keyframes:
    times: list[float]       # seconds from the start of the file
    change: list[float]      # mean absolute change from the previous keyframe; nan for the first
    brightness: list[float]
    frame_rate: Optional[float] = None
    width: int = 0
    height: int = 0
    duration: Optional[float] = None
    error: str = ""


def scan_keyframes(path: str, sample_seconds: float = 0.0) -> Keyframes:
    """Measure change and brightness from the keyframes of one file (read only).

    With sample_seconds the file is not read through: the scan seeks to the keyframe before every such step and
    decodes only that one, which is several times faster and still fine enough to find stretches over a minute."""
    import av

    kf = Keyframes([], [], [])
    try:
        with av.open(path, mode="r") as container:
            stream = container.streams.video[0]
            stream.codec_context.skip_frame = "NONKEY"
            kf.frame_rate = float(stream.average_rate) if stream.average_rate else None
            kf.width, kf.height = stream.width, stream.height
            kf.duration = container.duration / 1e6 if container.duration else None
            time_base = float(stream.time_base)
            origin = (stream.start_time or 0) * time_base
            previous = None
            frames = _sampled_frames(container, stream, kf.duration, sample_seconds) if sample_seconds > 0 and kf.duration else _all_frames(container, stream)
            for frame in frames:
                if frame.pts is None:
                    continue
                at = max(0.0, float(frame.pts * time_base - origin))
                if kf.times and at <= kf.times[-1] + 1e-3:  # two steps can land on the same keyframe
                    continue
                small = frame.reformat(width=SCAN_WIDTH, height=SCAN_HEIGHT, format="gray").to_ndarray().astype(np.float32)
                kf.times.append(at)
                kf.change.append(float(np.abs(small - previous).mean()) if previous is not None else float("nan"))
                kf.brightness.append(float(small.mean()))
                previous = small
    except Exception as e:  # an unreadable file is a result, not a crash
        kf.error = type(e).__name__
    return kf


def _all_frames(container, stream):
    for packet in container.demux(stream):
        try:
            frames = packet.decode()
        except Exception:  # a broken packet is a gap, found from the keyframe times
            continue
        yield from frames


def _sampled_frames(container, stream, duration: float, step: float):
    """The first keyframe at or before each step of the file."""
    start = stream.start_time or 0
    t = 0.0
    while t < duration:
        try:
            container.seek(start + int(t / float(stream.time_base)), stream=stream, backward=True, any_frame=False)
            frame = next(container.decode(stream), None)
        except Exception:
            frame = None
        if frame is not None:
            yield frame
        t += step


def stretches(times: list[float], flags: list[bool], end: float) -> list[Range]:
    """Time ranges covered by consecutive flagged keyframes. Each flagged keyframe covers up to the next one."""
    out = []
    for i, flag in enumerate(flags):
        if flag:
            out.append((times[i], times[i + 1] if i + 1 < len(times) else end))
    return merge_ranges(out)


@dataclass
class Assessment:
    decodable: bool
    frozen_fraction: float
    black_fraction: float
    klass: str
    usable: list[Range]
    note: str = ""


def assess(kf: Keyframes, duration: Optional[float], frozen_diff: float = FROZEN_DIFF, black_level: float = BLACK_LEVEL) -> Assessment:
    """Classify one file. Frozen or black stretches over a minute, and gaps over a minute, are not usable."""
    duration = duration or kf.duration or (kf.times[-1] if kf.times else 0.0)
    if not kf.times or not duration:
        return Assessment(False, 0.0, 0.0, "unusable", [], kf.error or "no frame could be decoded")
    n = len(kf.times)
    frozen_pairs = [c == c and c < frozen_diff for c in kf.change]  # c == c excludes the first keyframe's nan
    black = [b < black_level for b in kf.brightness]
    frozen_fraction = sum(frozen_pairs) / max(1, n - 1)
    black_fraction = sum(black) / n
    # A frozen pair (i-1, i) means the picture stood still from keyframe i-1 to keyframe i.
    frozen_ranges = merge_ranges([(kf.times[i - 1], kf.times[i]) for i in range(1, n) if frozen_pairs[i]])
    if frozen_ranges and frozen_pairs[-1]:
        frozen_ranges = merge_ranges(frozen_ranges + [(kf.times[-1], duration)])
    black_ranges = stretches(kf.times, black, duration)
    edges = [0.0] + kf.times + [duration]
    gaps = [(a, b) for a, b in zip(edges, edges[1:]) if b - a > LONG_STRETCH_S]
    bad = [r for r in merge_ranges(frozen_ranges + black_ranges) if r[1] - r[0] > LONG_STRETCH_S] + gaps
    if frozen_fraction > UNUSABLE_FRACTION or black_fraction > UNUSABLE_FRACTION:
        why = "frozen picture" if frozen_fraction > UNUSABLE_FRACTION else "black picture"
        return Assessment(True, frozen_fraction, black_fraction, "unusable", [], why)
    usable = subtract_ranges((0.0, duration), bad)
    if not usable:
        return Assessment(True, frozen_fraction, black_fraction, "unusable", [], "no usable stretch")
    note = f"{len(bad)} bad stretch(es) over {LONG_STRETCH_S:.0f} s" if bad else ""
    return Assessment(True, frozen_fraction, black_fraction, "partially_usable" if bad else "clean", usable, note)


def name_times(rel_path: str) -> tuple[Optional[datetime], Optional[datetime]]:
    """Start and end stamps written in a file name such as LABEL_20260917085959_20260917093444_513484."""
    m = STAMPED_RE.match(Path(rel_path).stem)
    if not m:
        return None, None

    def parse(text: Optional[str]) -> Optional[datetime]:
        try:
            return datetime.strptime(text, STAMP_FORMAT).replace(tzinfo=CAMPUS_TZ) if text else None
        except ValueError:
            return None

    return parse(m.group("start")), parse(m.group("end"))


def load_rooms(path: str | Path) -> dict[str, str]:
    p = Path(path)
    if not p.exists():
        return {}
    with open(p, encoding="utf-8-sig", newline="") as f:
        return {r["camera_id"].strip(): r["room"].strip() for r in csv.DictReader(f) if r.get("camera_id")}


def coverage_rows(files: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Usable minutes per camera, date and hour of the day."""
    cells: dict[tuple[str, str, int], list[Range]] = {}
    for row in files:
        if not row["start_iso"] or not row["usable"]:
            continue
        start = parse_when(row["start_iso"])
        for a, b in row["usable"]:
            t = start + timedelta(seconds=a)
            end = start + timedelta(seconds=b)
            while t < end:
                next_hour = t.replace(minute=0, second=0, microsecond=0) + timedelta(hours=1)
                upto = min(next_hour, end)
                key = (row["camera"], t.date().isoformat(), t.hour)
                cells.setdefault(key, []).append((t.timestamp(), upto.timestamp()))
                t = upto
    out = []
    for (cam, day, hour), ranges in sorted(cells.items()):
        out.append({"camera": cam, "date": day, "hour": hour, "usable_minutes": round(sum(b - a for a, b in merge_ranges(ranges)) / 60, 1)})
    return out


def _cache_key(row: dict[str, Any], sample_seconds: float = 0.0) -> str:
    return f"{row['rel_path']}|{row['size_bytes']}|{sample_seconds:g}"


def build_inventory(root: Path, out_dir: str | Path, cameras: Optional[str | Path] = None, offsets: Optional[str | Path] = None,
                    rooms_csv: str | Path = ROOMS_CSV, resolver: Optional[str | Path] = None, only_cameras: Optional[set[str]] = None,
                    only_dates: Optional[set[str]] = None, workers: int = 0, frozen_diff: float = FROZEN_DIFF,
                    black_level: float = BLACK_LEVEL, sample_seconds: float = 0.0, progress: Callable[[str], None] = print) -> dict[str, Any]:
    """Write files.csv and coverage.csv. Keyframe scans are cached, so a stopped run resumes where it was."""
    root = Path(root).resolve()
    out = safe_output(out_dir, root)
    out.mkdir(parents=True, exist_ok=True)
    before = snapshot_tree(root)
    build_footage_index(root, out / "index", cameras=cameras if cameras and Path(cameras).exists() else None, resolver=resolver,
                        clock_offsets=load_clock_offsets(offsets) if offsets and Path(offsets).exists() else None)
    rows = read_index(out / "index")
    rooms = load_rooms(rooms_csv)
    wanted = []
    for r in rows:
        day = (r.get("start_time") or "")[:10]
        if only_cameras and r["camera_code"] not in only_cameras:
            continue
        if only_dates and day not in only_dates:
            continue
        wanted.append(r)
    progress(f"{len(rows)} videos indexed, {len(wanted)} selected for scanning")

    cache_path = out / "scan_cache.jsonl"
    cache: dict[str, dict] = {}
    if cache_path.exists():
        for line in cache_path.read_text(encoding="utf-8").splitlines():
            try:
                item = json.loads(line)
            except ValueError:  # a run stopped mid write leaves a half line; that file is simply scanned again
                continue
            cache[item["key"]] = item
    todo = [r for r in wanted if _cache_key(r, sample_seconds) not in cache]
    workers = workers or max(1, (os.cpu_count() or 2) // 2)
    with open(cache_path, "a", encoding="utf-8") as log:
        if cache_path.stat().st_size and not cache_path.read_bytes().endswith(b"\n"):
            log.write("\n")
        def record(r: dict, kf: Keyframes) -> None:
            item = {"key": _cache_key(r, sample_seconds), "kf": kf.__dict__}
            cache[item["key"]] = item
            log.write(json.dumps(item) + "\n")
            log.flush()

        if workers == 1 or len(todo) <= 1:
            for i, r in enumerate(todo, 1):
                record(r, scan_keyframes(str(root / r["rel_path"]), sample_seconds))
                progress(f"scanned {i} of {len(todo)}")
        else:
            with ProcessPoolExecutor(max_workers=workers) as pool:
                futures = {pool.submit(scan_keyframes, str(root / r["rel_path"]), sample_seconds): r for r in todo}
                for i, fut in enumerate(as_completed(futures), 1):
                    record(futures[fut], fut.result())
                    if i % 10 == 0 or i == len(todo):
                        progress(f"scanned {i} of {len(todo)}")

    files: list[dict[str, Any]] = []
    for r in wanted:
        kf = Keyframes(**cache[_cache_key(r, sample_seconds)]["kf"])
        duration = r["duration_s"] or kf.duration
        a = assess(kf, duration, frozen_diff, black_level)
        name_start, name_end = name_times(r["rel_path"])
        start = parse_when(r["start_time"]) if r["start_time"] else name_start
        end = name_end or (start + timedelta(seconds=duration) if start and duration else None)
        changes = [c for c in kf.change if c == c]
        files.append({
            "camera": r["camera_code"], "room": rooms.get(r["camera_code"], ""), "date": start.date().isoformat() if start else "",
            "start": start.strftime("%H:%M:%S") if start else "", "end": end.strftime("%H:%M:%S") if end else "",
            "duration_s": round(duration, 1) if duration else "", "frame_rate": round(kf.frame_rate, 3) if kf.frame_rate else "",
            "width": kf.width or "", "height": kf.height or "", "size_bytes": r["size_bytes"], "decodable": "yes" if a.decodable else "no",
            "frozen_fraction": round(a.frozen_fraction, 4), "black_fraction": round(a.black_fraction, 4), "class": a.klass,
            "usable_ranges": ranges_to_text(a.usable), "mean_brightness": round(float(np.mean(kf.brightness)), 1) if kf.brightness else "",
            "median_change": round(float(np.median(changes)), 3) if changes else "", "keyframes": len(kf.times),
            "start_iso": start.isoformat() if start else "", "end_iso": end.isoformat() if end else "", "video_id": r["video_id"],
            "rel_path": r["rel_path"], "note": a.note or r.get("error") or "", "usable": a.usable})
    files.sort(key=lambda f: (f["camera"], f["start_iso"], f["rel_path"]))
    write_csv(out / "files.csv", files, FILE_COLUMNS)
    write_csv(out / "coverage.csv", coverage_rows(files), COVERAGE_COLUMNS)
    integrity = compare_snapshots(before, snapshot_tree(root))
    (out / "integrity.txt").write_text("\n".join(integrity.lines()) + "\n", encoding="utf-8")
    counts: dict[str, int] = {}
    for f in files:
        counts[f["class"]] = counts.get(f["class"], 0) + 1
    return {"files": len(files), "classes": counts, "unchanged": integrity.unchanged, "out": str(out),
            "usable_hours": round(sum(sum(b - a for a, b in f["usable"]) for f in files) / 3600, 2)}
