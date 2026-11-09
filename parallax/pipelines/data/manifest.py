"""Data source manifests.

A manifest is a YAML file in ``configs/data/`` that lists where footage comes from and under
what terms it may be used. Two kinds of entries are supported:

``videos``
    Video files (or glob patterns) with a site, camera id, start time, consent decision,
    licence string and the list of allowed uses. Fields may use ``{stem}`` and ``{name}``,
    which are replaced by the file's stem and file name, so one glob entry can describe a
    whole folder of camera files. ``{camera}`` is the stem without its date token, so
    ``cam01_20260901T090000.mp4`` gives camera ``cam01``. ``start_time: from_filename`` reads a date such as
    ``20260901`` or ``20260901T093000`` from the file name, falling back to
    ``start_time_fallback`` when the name has none.

``datasets``
    Public datasets that are not plain video folders (image Re-ID sets, text-to-person sets).
    They are registered by name and local root, and they pass through the same licence gate.

``footage_roots``
    Folders that hold original footage. Nothing is ever written inside them: the pipeline
    refuses an output folder there, and the folder of every source video is protected the same
    way even when it is not listed.

The manifest also carries the settings of every stage, so a release is fully described by its
manifest plus the bytes of its source files.
"""

from __future__ import annotations

import datetime as dt
import glob as _glob
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import yaml

from parallax.pipelines.data.common import DataPipelineError

VALID_CONSENT = {"granted", "refused", "public_dataset"}

DEFAULT_SETTINGS: dict[str, Any] = {
    "split": {
        "train": 0.7,
        "val": 0.15,
        "test": 0.15,
        "seed": "parallax",
        "gold_seed_clips": 4,
        "audit_fraction": 0.1,
    },
    "quality": {
        "sample_every": 5,
        "blur_threshold": 60.0,
        "dark_mean": 40.0,
        "bright_mean": 215.0,
        "gap_factor": 1.5,
        "frozen_diff": 0.5,
        "frozen_min_run": 3,
    },
    "restore": {"method": "none", "params": {}},
    "segment": {"clip_seconds": 10.0, "min_clip_seconds": 1.0, "backend": "auto", "write_proxies": False},
    "annotate": {
        "annotator": "motion",
        "input": "original",
        "params": {},
        "events": {"loiter_seconds": 20.0, "fast_speed_px_s": 250.0},
    },
}


@dataclass
class VideoSource:
    """One concrete video file after glob expansion."""

    path: Optional[Path]
    pattern: str
    site: str
    camera_id: str
    start_time: Optional[dt.datetime]
    consent: str
    licence: str
    allowed_uses: list[str]
    source_type: str = "recording"
    dataset: Optional[str] = None
    notes: str = ""
    extra: dict[str, Any] = field(default_factory=dict)

    @property
    def exists(self) -> bool:
        return self.path is not None and self.path.exists()


@dataclass
class DatasetSource:
    name: str
    root: Optional[Path]
    root_pattern: str
    consent: str
    licence: str
    allowed_uses: list[str]
    access: str = ""
    requires_agreement: bool = False
    agreement_on_file: bool = False
    gated: bool = False
    url: str = ""
    modality: str = ""
    used_by: list[str] = field(default_factory=list)
    fetch: str = ""

    @property
    def exists(self) -> bool:
        return self.root is not None and self.root.exists()


@dataclass
class Manifest:
    path: Path
    name: str
    description: str
    purpose: str
    timezone: dt.tzinfo
    videos: list[VideoSource]
    datasets: list[DatasetSource]
    holdout_sites: list[str]
    include_corrections: bool
    settings: dict[str, Any]
    raw: dict[str, Any]
    footage_roots: list[Path] = field(default_factory=list)

    def stage_settings(self, stage: str) -> dict[str, Any]:
        return self.settings.get(stage, {})


def _deep_merge(base: dict[str, Any], over: dict[str, Any]) -> dict[str, Any]:
    out = dict(base)
    for k, v in (over or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = v
    return out


def _parse_tz(value: Any) -> dt.tzinfo:
    if value in (None, "", "UTC", "utc"):
        return dt.timezone.utc
    s = str(value).strip()
    sign = -1 if s.startswith("-") else 1
    hh, _, mm = s.lstrip("+-").partition(":")
    try:
        return dt.timezone(sign * dt.timedelta(hours=int(hh), minutes=int(mm or 0)))
    except ValueError as e:
        raise DataPipelineError(f"timezone must be an offset like '+05:00', got {value!r}") from e


def _parse_time(value: Any, tz: dt.tzinfo) -> Optional[dt.datetime]:
    if value in (None, ""):
        return None
    if isinstance(value, dt.datetime):
        t = value
    elif isinstance(value, dt.date):
        t = dt.datetime(value.year, value.month, value.day)
    else:
        try:
            t = dt.datetime.fromisoformat(str(value))
        except ValueError as e:
            raise DataPipelineError(f"start_time {value!r} is not an ISO 8601 timestamp") from e
    if t.tzinfo is None:
        t = t.replace(tzinfo=tz)
    return t


def _base_dirs(manifest_path: Path) -> list[Path]:
    """Folders that relative paths in a manifest are tried against, in order."""
    bases = [Path.cwd()]
    for parent in manifest_path.resolve().parents:
        if (parent / "configs").is_dir():
            bases.append(parent)
            break
    bases.append(manifest_path.resolve().parent)
    seen, out = set(), []
    for b in bases:
        if str(b) not in seen:
            seen.add(str(b))
            out.append(b)
    return out


def _expand(pattern: str, bases: list[Path]) -> list[Path]:
    p = Path(pattern).expanduser()
    if p.is_absolute():
        hits = sorted(Path(h) for h in _glob.glob(str(p), recursive=True))
        return hits if hits else []
    for base in bases:
        hits = sorted(Path(h) for h in _glob.glob(str(base / pattern), recursive=True))
        if hits:
            return hits
    return []


def _resolve_dir(pattern: str, bases: list[Path]) -> Optional[Path]:
    if not pattern:
        return None
    p = Path(pattern).expanduser()
    if p.is_absolute():
        return p
    for base in bases:
        if (base / p).exists():
            return base / p
    return bases[0] / p


_NAME_TS = re.compile(r"(\d{4})-?(\d{2})-?(\d{2})(?:[T_ -]?(\d{2})(\d{2})(\d{2})?)?")


def _time_from_name(path: Optional[Path], tz: dt.tzinfo) -> Optional[dt.datetime]:
    """Find ``YYYYMMDD``, ``YYYY-MM-DD`` or ``YYYYMMDDTHHMMSS`` in a file name."""
    if path is None:
        return None
    m = _NAME_TS.search(path.stem)
    if not m:
        return None
    y, mo, d, hh, mm, ss = (int(x) if x else 0 for x in m.groups())
    try:
        return dt.datetime(y, mo, d, hh, mm, ss, tzinfo=tz)
    except ValueError:
        return None


def _camera_from_stem(stem: str) -> str:
    """The file stem without its date or time token: ``cam01_20260901T090000`` gives ``cam01``."""
    out = _NAME_TS.sub("", stem).strip("_-. ")
    return re.sub(r"[_\-. ]{2,}", "_", out) or stem


def _fmt(value: Any, path: Optional[Path]) -> Any:
    if isinstance(value, str) and path is not None:
        return (value.replace("{stem}", path.stem).replace("{name}", path.name)
                .replace("{camera}", _camera_from_stem(path.stem)))
    return value


def load_manifest(path: str | Path) -> Manifest:
    """Read and validate a manifest. Missing files are not an error here; ingest reports them."""
    path = Path(path)
    if not path.exists():
        raise DataPipelineError(f"manifest not found: {path}. Pass --manifest with a file from configs/data/.")
    raw = yaml.safe_load(path.read_text()) or {}
    tz = _parse_tz(raw.get("timezone"))
    defaults = raw.get("defaults", {}) or {}
    bases = _base_dirs(path)
    settings = _deep_merge(DEFAULT_SETTINGS, {k: raw[k] for k in DEFAULT_SETTINGS if k in raw})

    videos: list[VideoSource] = []
    for i, entry in enumerate(raw.get("videos", []) or []):
        e = {**defaults, **(entry or {})}
        pattern = e.get("path")
        if not pattern:
            raise DataPipelineError(f"videos[{i}] in {path} has no 'path'")
        consent = str(e.get("consent", "")).strip()
        if consent not in VALID_CONSENT:
            raise DataPipelineError(
                f"videos[{i}] ({pattern}) has consent {consent!r}; expected one of {sorted(VALID_CONSENT)}"
            )
        hits = _expand(str(pattern), bases)
        targets: list[Optional[Path]] = hits if hits else [None]
        for hit in targets:
            known = {"path", "site", "camera_id", "start_time", "start_time_fallback", "consent", "licence",
                     "allowed_uses", "source_type", "dataset", "notes"}
            videos.append(
                VideoSource(
                    path=hit,
                    pattern=str(pattern),
                    site=str(_fmt(e.get("site", "demo"), hit)),
                    camera_id=str(_fmt(e.get("camera_id", "{stem}"), hit)) if hit else str(e.get("camera_id", "")),
                    start_time=(
                        (_time_from_name(hit, tz) or _parse_time(e.get("start_time_fallback"), tz))
                        if e.get("start_time") == "from_filename"
                        else _parse_time(e.get("start_time"), tz)
                    ),
                    consent=consent,
                    licence=str(e.get("licence", "")),
                    allowed_uses=[str(u) for u in (e.get("allowed_uses") or [])],
                    source_type=str(e.get("source_type", "public_dataset" if consent == "public_dataset" else "recording")),
                    dataset=e.get("dataset"),
                    notes=str(e.get("notes", "")),
                    extra={k: v for k, v in e.items() if k not in known},
                )
            )

    datasets: list[DatasetSource] = []
    for i, entry in enumerate(raw.get("datasets", []) or []):
        e = entry or {}
        if "name" not in e:
            raise DataPipelineError(f"datasets[{i}] in {path} has no 'name'")
        consent = str(e.get("consent", "public_dataset"))
        if consent not in VALID_CONSENT:
            raise DataPipelineError(f"dataset {e['name']} has consent {consent!r}; expected one of {sorted(VALID_CONSENT)}")
        root_pattern = str(e.get("root", ""))
        datasets.append(
            DatasetSource(
                name=str(e["name"]),
                root=_resolve_dir(root_pattern, bases),
                root_pattern=root_pattern,
                consent=consent,
                licence=str(e.get("licence", "")),
                allowed_uses=[str(u) for u in (e.get("allowed_uses") or [])],
                access=str(e.get("access", "")),
                requires_agreement=bool(e.get("requires_agreement", False)),
                agreement_on_file=bool(e.get("agreement_on_file", False)),
                gated=bool(e.get("gated", False)),
                url=str(e.get("url", "")),
                modality=str(e.get("modality", "")),
                used_by=[str(m) for m in (e.get("used_by") or [])],
                fetch=str(e.get("fetch", "")),
            )
        )

    corrections = raw.get("corrections") or {}
    return Manifest(
        path=path,
        name=str(raw.get("name") or path.stem),
        description=str(raw.get("description", "")),
        purpose=str(raw.get("purpose", "research")),
        timezone=tz,
        videos=videos,
        datasets=datasets,
        holdout_sites=[str(s) for s in (raw.get("holdout_sites") or [])],
        include_corrections=bool(corrections.get("from_store", False)),
        settings=settings,
        raw=raw,
        footage_roots=[r for r in (_resolve_dir(str(x), bases) for x in (raw.get("footage_roots") or [])) if r is not None],
    )
