"""The footage index: one row per campus video, built without writing anything near the footage.

Real campus file names cannot be trusted for time. The three recorders name files in three
styles:

* ``stamped``: a label followed by a 14 digit start stamp and sometimes an end stamp, such as
  ``CH01_20260917083000_20260917090500.mp4``. The start comes from the name.
* ``digits_timestamp``: a name made only of digits that encodes the start time in some layout.
  The layout is chosen per camera folder and name length, and accepted only when at least 90
  percent of the files agree with the date folder they sit in.
* ``digits_counter``: a name made only of digits that is a counter, not a time (697 such files
  were found). Its start comes from a resolver file, built from the container ``creation_time``
  tag or from the order of the files, or set by hand. Without a resolver row it is
  ``unresolved``: it is still indexed, but excluded from every time based feature.

Anything else is ``other`` and needs a manual resolver row.

A recorder export sometimes adds a whole extra top-level folder for one date range, holding its
own copy of each camera's subfolder (seen on the SEECS share: a week's export sat beside the
per-camera folders instead of inside them). Such a folder is not a camera; its files are
re-homed under the matching camera folder's own code instead of being given a bogus code of
their own, which would otherwise misnumber every camera after it under natural order.

Each row records the camera code, the path relative to the footage root, size, duration, start
time, where the start time came from (``file_name``, ``creation_tag``, ``order`` or ``manual``),
the camera's clock offset, the corrected start time (start plus offset) that every time based
feature uses, and a status. Durations and creation tags come from container headers
read with ffprobe, or with PyAV when ffprobe is not installed. No file is opened for writing,
the output folder must lie outside the footage root, and the tree is snapshotted before and after
the run so that any change is reported.
"""

from __future__ import annotations

import csv
import datetime as dt
import hashlib
import json
import re
import shutil
import subprocess
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Optional

import yaml

from parallax.core.footage import FootageGuard, compare_snapshots, snapshot_tree
from parallax.pipelines.data.common import DataPipelineError

INDEX_FILE = "footage_index.csv"
SUMMARY_FILE = "footage_index_summary.json"
DEFAULT_EXTENSIONS = (".mp4", ".mkv", ".avi", ".mov", ".ts")

STAMPED_RE = re.compile(r"^(?P<label>.*?)_(?P<start>\d{14})(?:_(?P<end>\d{14}))?", re.ASCII)
STAMP_FORMAT = "%Y%m%d%H%M%S"
DAY_FIRST_FOLDER = re.compile(r"(\d{2})-(\d{2})-(\d{4})")
YEAR_FIRST_FOLDER = re.compile(r"(\d{4})-(\d{2})-(\d{2})")
DIGIT_LAYOUTS = (("%Y%m%d%H%M%S", "year month day"), ("%d%m%Y%H%M%S", "day month year"), ("%m%d%Y%H%M%S", "month day year"))
TIME_SOURCES = ("file_name", "creation_tag", "order", "manual")

COLUMNS = ["video_id", "camera_code", "rel_path", "size_bytes", "duration_s", "start_time", "start_time_source",
           "time_status", "clock_offset_s", "corrected_start_time", "naming_style", "status", "error"]


@dataclass
class IndexRow:
    video_id: str
    camera_code: str
    rel_path: str
    size_bytes: int
    duration_s: Optional[float]
    start_time: Optional[str]
    start_time_source: Optional[str]
    time_status: str
    clock_offset_s: float
    corrected_start_time: Optional[str]
    naming_style: str
    status: str
    error: str = ""


def natural_key(text: str) -> list:
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", text)]


def parse_tz(value: Any) -> dt.tzinfo:
    if value in (None, "", "UTC", "utc"):
        return dt.timezone.utc
    s = str(value).strip()
    sign = -1 if s.startswith("-") else 1
    hh, _, mm = s.lstrip("+-").partition(":")
    return dt.timezone(sign * dt.timedelta(hours=int(hh), minutes=int(mm or 0)))


def folder_date(parts: tuple[str, ...] | list[str]) -> Optional[dt.date]:
    """Date from the nearest parent folder named like 17-09-2026 or 2026-09-17."""
    for part in reversed(list(parts)):
        for pattern, order in ((DAY_FIRST_FOLDER, "dmy"), (YEAR_FIRST_FOLDER, "ymd")):
            m = pattern.fullmatch(part.strip())
            if m:
                a, b, c = (int(g) for g in m.groups())
                day, month, year = (a, b, c) if order == "dmy" else (c, b, a)
                try:
                    return dt.date(year, month, day)
                except ValueError:
                    continue
    return None


def _strptime(text: str, fmt: str) -> Optional[dt.datetime]:
    try:
        return dt.datetime.strptime(text, fmt)
    except ValueError:
        return None


def load_camera_config(path: Optional[str | Path]) -> dict[str, Any]:
    if not path:
        return {"timezone": "+05:00", "folder_codes": "natural_order", "cameras": {}}
    p = Path(path)
    if not p.exists():
        raise DataPipelineError(f"camera map {p} not found; pass --cameras configs/sites/campus_cameras.yaml")
    return yaml.safe_load(p.read_text(encoding="utf-8")) or {}


def resolve_passthrough_tops(files: list[dict[str, Any]], aliases: Optional[dict[str, str]] = None) -> None:
    """Re-home files sitting under a pass-through top folder (one whose own immediate
    subfolders are themselves other top folders' names) to the camera folder they actually
    belong to, in place, by rewriting each such file's ``top``. A camera folder legitimately
    named after another one does not trigger this: the test is that the folder holds mostly
    *other folders* named like siblings, not files of its own.

    ``aliases`` names a child folder that is the same camera as another top folder under a
    different name (seen on the SEECS share: the same two cameras' folders dropped their common
    "SEECS " prefix inside one week's export). This is never guessed: a mismatch is left alone,
    with its own folder code, until a person adds the pair to ``passthrough_aliases`` in the
    camera map, so two different cameras are never silently merged."""
    aliases = aliases or {}
    children: dict[str, set[str]] = defaultdict(set)
    own_files: dict[str, int] = defaultdict(int)
    for f in files:
        parts = f["rel"].split("/")
        if len(parts) > 2:
            children[parts[0]].add(parts[1])
        elif len(parts) == 2:
            own_files[parts[0]] += 1
    all_tops = set(children) | set(own_files)
    for top, kids in children.items():
        named = {k: aliases.get(k, k) for k in kids}
        matching = {k for k, real in named.items() if real in all_tops and real != top}
        if own_files.get(top, 0) == 0 and matching and len(matching) >= len(kids) / 2:
            for f in files:
                parts = f["rel"].split("/")
                if parts[0] == top and len(parts) > 2 and parts[1] in matching:
                    f["top"] = named[parts[1]]


def assign_folder_codes(tops: list[str], cfg: dict[str, Any]) -> dict[str, str]:
    """Top-level folder name to camera code, F01 onward in natural order, or from the private map."""
    private = cfg.get("private_folder_map")
    if private:
        data = json.loads(Path(private).read_text(encoding="utf-8"))
        table = data.get("folder_codes", data)
        missing = [t for t in tops if t not in table]
        if missing:
            raise DataPipelineError(f"{len(missing)} camera folders are not in the private folder map {private}")
        return {t: table[t] for t in tops}
    return {top: f"F{i:02d}" for i, top in enumerate(sorted(tops, key=natural_key), start=1)}


def make_video_id(code: str, rel_path: str) -> str:
    return f"{code}-{hashlib.sha1(rel_path.encode('utf-8')).hexdigest()[:10]}"


# Header readers. Each returns {"duration": seconds or None, "created": aware datetime or None,
# "error": "" or a short reason}. None of them writes to the file.

def probe_ffprobe(path: Path, timeout: int = 60) -> dict[str, Any]:
    exe = shutil.which("ffprobe")
    cmd = [exe, "-v", "error", "-show_entries", "format=duration:format_tags=creation_time", "-of", "json", str(path)]
    try:
        run = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        data = json.loads(run.stdout or "{}")
    except (subprocess.TimeoutExpired, OSError, json.JSONDecodeError) as e:
        return {"duration": None, "created": None, "error": f"ffprobe failed: {type(e).__name__}"}
    fmt = data.get("format") or {}
    return {"duration": _float(fmt.get("duration")), "created": _parse_created((fmt.get("tags") or {}).get("creation_time")),
            "error": "" if fmt else (run.stderr.strip()[-200:] or "no container header")}


def probe_pyav(path: Path) -> dict[str, Any]:
    try:
        import av
    except ImportError:
        return {"duration": None, "created": None, "error": "neither ffprobe nor PyAV is installed"}
    try:
        with av.open(str(path), mode="r") as container:
            duration = container.duration / 1_000_000 if container.duration else None
            if duration is None and container.streams.video:
                s = container.streams.video[0]
                if s.duration and s.time_base:
                    duration = float(s.duration * s.time_base)
            created = _parse_created((container.metadata or {}).get("creation_time"))
        return {"duration": duration, "created": created, "error": ""}
    except Exception as e:  # PyAV raises its own error types for damaged containers.
        return {"duration": None, "created": None, "error": f"unreadable header: {type(e).__name__}"}


def default_probe() -> Callable[[Path], dict[str, Any]]:
    return probe_ffprobe if shutil.which("ffprobe") else probe_pyav


def _float(text: Any) -> Optional[float]:
    try:
        v = float(text)
        return v if v > 0 else None
    except (TypeError, ValueError):
        return None


def _parse_created(raw: Any) -> Optional[dt.datetime]:
    if not raw:
        return None
    try:
        t = dt.datetime.fromisoformat(str(raw).replace("Z", "+00:00"))
    except ValueError:
        return None
    return t if t.tzinfo else t.replace(tzinfo=dt.timezone.utc)


def read_resolver(path: Optional[str | Path]) -> dict[tuple[str, str, str], dict[str, str]]:
    """Resolver rows keyed by (camera code, date folder, digits or file stem)."""
    if not path:
        return {}
    out: dict[tuple[str, str, str], dict[str, str]] = {}
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            src = (row.get("start_time_source") or "").strip()
            if row.get("start_time") and src not in TIME_SOURCES:
                raise DataPipelineError(f"resolver {path}: start_time_source {src!r} must be one of {TIME_SOURCES}")
            key = (row["folder_code"].strip(), (row.get("date_folder") or "").strip(), row["digits"].strip())
            out[key] = row
    return out


def _resolve_digit_layouts(files: list[dict[str, Any]], tz: dt.tzinfo) -> None:
    """Choose, per camera folder and name length, the digit layout that matches the date folders."""
    groups: dict[tuple[str, int], list[dict[str, Any]]] = defaultdict(list)
    for f in files:
        if f["style"] == "digits":
            groups[(f["code"], len(f["stem"]))].append(f)
    for items in groups.values():
        length = len(items[0]["stem"])
        offsets = [0] if length == 14 else [0, length - 14]
        known = [f for f in items if f["day"]]
        best = None
        for fmt, _label in DIGIT_LAYOUTS:
            for off in offsets:
                agree = valid = 0
                for f in items:
                    t = _strptime(f["stem"][off:off + 14], fmt)
                    if t is None:
                        continue
                    valid += 1
                    if f["day"] and t.date() == f["day"] and 5 <= t.hour < 22:
                        agree += 1
                if best is None or (agree, valid) > best[0]:
                    best = ((agree, valid), fmt, off)
        (agree, valid), fmt, off = best
        accepted = agree / len(known) >= 0.9 if known else (valid / len(items) >= 0.95 and length == 14)
        for f in items:
            if accepted:
                f["style"] = "digits_timestamp"
                f["start"] = _strptime(f["stem"][off:off + 14], fmt).replace(tzinfo=tz)
                f["source"] = "file_name"
            else:
                f["style"] = "digits_counter"


def build_footage_index(root: str | Path, out_dir: str | Path, cameras: Optional[str | Path] = None,
                        resolver: Optional[str | Path] = None, clock_offsets: Optional[dict[str, float]] = None,
                        probe: Optional[Callable[[Path], dict[str, Any]]] = None, ctx: Any = None) -> dict[str, Any]:
    """Index every video under ``root`` and write the index to ``out_dir``. Returns the summary."""
    root = Path(root)
    if not root.is_dir():
        raise DataPipelineError(f"footage root {root} is not a folder")
    guard = FootageGuard.for_roots([root])
    out = guard.check_output(out_dir)
    cfg = load_camera_config(cameras)
    tz = parse_tz(cfg.get("timezone"))
    exts = {e.lower() for e in (cfg.get("extensions") or DEFAULT_EXTENSIONS)}
    skip = {d.lower() for d in (cfg.get("skip_dirs") or [])}
    probe = probe or default_probe()
    offsets = clock_offsets or {}
    resolved_rows = read_resolver(resolver)

    before = snapshot_tree(root)
    files: list[dict[str, Any]] = []
    for rel in sorted(before, key=natural_key):
        parts = rel.split("/")
        if Path(rel).suffix.lower() not in exts or any(p.lower() in skip for p in parts[:-1]):
            continue
        stem = Path(parts[-1]).stem
        f: dict[str, Any] = {"rel": rel, "top": parts[0] if len(parts) > 1 else "", "stem": stem,
                             "day": folder_date(parts[:-1]), "start": None, "source": None, "style": "other"}
        m = STAMPED_RE.match(stem)
        if stem.isdigit() and len(stem) >= 8:
            f["style"] = "digits"
        elif m and _strptime(m.group("start"), STAMP_FORMAT):
            f["style"] = "stamped"
            f["start"] = _strptime(m.group("start"), STAMP_FORMAT).replace(tzinfo=tz)
            f["source"] = "file_name"
        files.append(f)
    if not files:
        raise DataPipelineError(f"no video files with extensions {sorted(exts)} were found under {root}")

    resolve_passthrough_tops(files, cfg.get("passthrough_aliases"))
    codes = assign_folder_codes(sorted({f["top"] for f in files}), cfg)
    for f in files:
        f["code"] = codes[f["top"]]
    _resolve_digit_layouts(files, tz)

    rows: list[IndexRow] = []
    for f in files:
        head = probe(root / f["rel"])
        status = "ok" if head.get("duration") else "unreadable"
        key = (f["code"], f["day"].isoformat() if f["day"] else "", f["stem"])
        manual = resolved_rows.get(key) or resolved_rows.get((f["code"], "", f["stem"]))
        start, source = f["start"], f["source"]
        if manual and manual.get("start_time") and (start is None or manual.get("start_time_source") == "manual"):
            t = dt.datetime.fromisoformat(manual["start_time"])
            start, source = (t if t.tzinfo else t.replace(tzinfo=tz)), manual["start_time_source"]
        rows.append(IndexRow(
            video_id=make_video_id(f["code"], f["rel"]), camera_code=f["code"], rel_path=f["rel"],
            size_bytes=before[f["rel"]][0], duration_s=round(head["duration"], 3) if head.get("duration") else None,
            start_time=start.isoformat() if start else None, start_time_source=source,
            time_status="resolved" if start else "unresolved", clock_offset_s=float(offsets.get(f["code"], 0.0)),
            corrected_start_time=(start + dt.timedelta(seconds=float(offsets.get(f["code"], 0.0)))).isoformat() if start else None,
            naming_style=f["style"], status=status, error=head.get("error", "") if status != "ok" else "",
        ))

    after = snapshot_tree(root)
    integrity = compare_snapshots(before, after)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / INDEX_FILE, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=COLUMNS)
        w.writeheader()
        for r in rows:
            w.writerow({k: ("" if v is None else v) for k, v in asdict(r).items()})
    summary = summarise(rows)
    summary.update({"cameras": {c: (cfg.get("cameras") or {}).get(c, {}) for c in sorted(set(codes.values()))},
                    "timezone": str(cfg.get("timezone", "+05:00")), "integrity": integrity.to_dict(),
                    "index_file": INDEX_FILE})
    (out / SUMMARY_FILE).write_text(json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8")
    (out / "integrity.txt").write_text("\n".join(integrity.lines()) + "\n", encoding="utf-8")
    if ctx is not None:
        ctx.log.append("footage.index", "data_pipeline", {"videos": len(rows), "counts": summary["counts"],
                                                          "integrity_unchanged": integrity.unchanged})
    return summary


def summarise(rows: list[IndexRow]) -> dict[str, Any]:
    def count(attr: str) -> dict[str, int]:
        out: dict[str, int] = defaultdict(int)
        for r in rows:
            out[str(getattr(r, attr))] += 1
        return dict(sorted(out.items()))

    per_camera: dict[str, dict[str, Any]] = {}
    for r in rows:
        c = per_camera.setdefault(r.camera_code, {"videos": 0, "hours": 0.0, "unresolved": 0, "unreadable": 0})
        c["videos"] += 1
        c["hours"] = round(c["hours"] + (r.duration_s or 0) / 3600, 3)
        c["unresolved"] += r.time_status == "unresolved"
        c["unreadable"] += r.status != "ok"
    return {"counts": {"videos": len(rows), "naming_style": count("naming_style"), "time_status": count("time_status"),
                       "start_time_source": count("start_time_source"), "status": count("status")},
            "hours": round(sum(r.duration_s or 0 for r in rows) / 3600, 3), "per_camera": per_camera}


def load_clock_offsets(path: str | Path) -> dict[str, float]:
    """Per-camera clock offsets in seconds from a YAML file with an ``offsets`` mapping.

    The offset is added to a camera's recorded time to give true time, so a camera whose clock
    runs 40 seconds behind has an offset of +40.
    """
    from parallax.core.config import read_clock_offsets

    try:
        return read_clock_offsets(path)
    except (TypeError, ValueError, FileNotFoundError) as e:
        raise DataPipelineError(f"clock offsets in {path} must be numbers of seconds per camera code") from e


def read_index(path: str | Path) -> list[dict[str, Any]]:
    """Read an index CSV back with numbers and empty fields typed."""
    p = Path(path)
    if p.is_dir():
        p = p / INDEX_FILE
    rows = []
    with open(p, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            r["size_bytes"] = int(r["size_bytes"])
            r["duration_s"] = float(r["duration_s"]) if r["duration_s"] else None
            r["clock_offset_s"] = float(r["clock_offset_s"] or 0)
            for k in ("start_time", "start_time_source", "corrected_start_time", "error"):
                r[k] = r[k] or None
            rows.append(r)
    return rows


def resolve_bare_names(bare_csv: str | Path, out_csv: str | Path, timezone: str = "+05:00") -> dict[str, int]:
    """Turn the bare_names.csv written by inspect_bare_names.py into a resolver file.

    A file with a ``creation_time`` tag gets that time, converted from UTC to the site's time
    zone (source ``creation_tag``). A file without one follows the file before it in the same
    camera folder and day, sorted by its digits, when that file has a start and a duration
    (source ``order``, which is weaker evidence and is labelled as such). Every other file stays
    unresolved. A person can add rows with source ``manual``, which always win.
    """
    tz = parse_tz(timezone)
    groups: dict[tuple[str, str], list[dict[str, str]]] = defaultdict(list)
    with open(bare_csv, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            groups[(row["folder_code"], row["date_folder"])].append(row)
    counts = {"creation_tag": 0, "order": 0, "unresolved": 0}
    out_rows = []
    for (code, day), items in sorted(groups.items()):
        prev_start: Optional[dt.datetime] = None
        prev_dur: Optional[float] = None
        for row in sorted(items, key=lambda r: int(r["digits"])):
            start, source = None, ""
            created = _parse_created(row.get("creation_time_utc"))
            if created:
                start, source = created.astimezone(tz), "creation_tag"
            elif prev_start is not None and prev_dur:
                start, source = prev_start + dt.timedelta(seconds=prev_dur), "order"
            counts[source or "unresolved"] += 1
            out_rows.append({"folder_code": code, "date_folder": day, "digits": row["digits"],
                             "start_time": start.isoformat() if start else "", "start_time_source": source})
            prev_start, prev_dur = start, _float(row.get("duration_s"))
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["folder_code", "date_folder", "digits", "start_time", "start_time_source"])
        w.writeheader()
        w.writerows(out_rows)
    return counts
