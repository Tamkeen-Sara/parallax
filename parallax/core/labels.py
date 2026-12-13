"""The shared label schema.

Every dataset, public or campus, is mapped into these classes before any module trains or is
evaluated on it, so combining datasets never needs code changes in a module. The schema has one
version string. Any change to a class list bumps the version and adds an entry to ``MIGRATIONS``
that says what changed and how older label files are read.

Every label says what it was taken from in a ``source`` reference (a video and frame or time
range, a clip, a tracklet, or an item of a public dataset), because a label that cannot be traced
to its pixels can be neither audited nor used for training. A label may also carry
``produced_by`` (human, model, rule or dataset) and, once the annotation engine exists, the id of
the Event Record it was derived from.

Label types, grouped by the module that needs them:

* Shared perception: ``person_box``, ``track``, ``pose`` (COCO-17), ``object``.
* Module 1: ``anomaly`` (an event class with severity and a range, or a reviewed ``normal``).
* Module 2: ``identity`` (pseudonymous id, optional outfit id), ``identity_pair`` (same,
  different, cannot tell or bad tracklet), ``tracklet_purity`` (did the track switch people).
* Modules 2 and 3: ``attributes`` (clothing, including ``outer_layer`` and ``coverage_level``).
* Module 3: ``description`` (an image-text pair: text anchored to a crop or tracklet) and
  ``search_query`` (an operator style query with the sightings that truly match it).

``concealing_attire`` is an evaluation stratum derived from ``coverage_level``. It exists so error
rates can be reported per group. Code that makes a decision (detection, matching, routing,
alerting, search ranking) must never read it; a test scans the decision code for the name.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Optional

import yaml

SCHEMA_VERSION = "0.1"

LABEL_TYPES = ("person_box", "track", "pose", "object", "anomaly", "identity", "identity_pair",
               "tracklet_purity", "attributes", "description", "search_query")


@dataclass(frozen=True)
class AnomalyClass:
    name: str
    description: str
    scene_dependent: bool


# Version 0.1 is a candidate set built from public anomaly datasets and the plan. It must be
# revised after the first pre-screen review of real campus footage. A scene dependent class is
# an action that is normal in one place and abnormal in another (running on a sports ground
# against running in a corridor), so it is judged against the camera's idea of normal.
ANOMALY_CLASSES: dict[str, AnomalyClass] = {c.name: c for c in (
    AnomalyClass("fall", "A person falls to the ground and stays low.", False),
    AnomalyClass("fight", "Two or more people strike, push or grapple each other.", False),
    AnomalyClass("abandoned_object", "An object is left behind after its owner walks away.", True),
    AnomalyClass("loitering", "A person stays in one place much longer than is usual for that camera.", True),
    AnomalyClass("climbing_or_trespass", "A person climbs a wall, fence or railing, or enters a closed area.", True),
    AnomalyClass("running", "A person runs where walking is usual.", True),
    AnomalyClass("crowd_gathering_or_surge", "A group forms quickly, or a crowd moves suddenly in one direction.", True),
    AnomalyClass("unknown", "Something unusual that fits no class above; it is clustered for an operator to name.", True),
)}

# An anomaly label may also say a range was reviewed and found normal. These negatives are what
# Tier 2 false alarm rates and the per-camera model of normal are measured and fitted on.
NORMAL = "normal"

# Values a mapping may use for source classes that are not anomalies or are dropped on purpose.
NON_ANOMALY_TARGETS = (NORMAL, "ignore")

SEVERITY = ("low", "medium", "high")

# The live platform uses five severity levels (parallax.core.schemas.Severity). Labels use three,
# because people agree poorly on finer grades. This table is how the two are compared. ``info``
# is not an event a person would label, so it has no label severity.
RUNTIME_SEVERITY_TO_LABEL: dict[str, Optional[str]] = {
    "info": None, "low": "low", "medium": "medium", "high": "high", "critical": "high",
}

OBJECT_CLASSES = ("bag", "backpack", "suitcase", "box", "laptop", "bicycle", "other")

COVERAGE_LEVELS = ("open", "partial", "full")

# Allowed values per clothing attribute. ``None`` means free text (a colour word, for example).
ATTRIBUTES: dict[str, Optional[tuple[str, ...]]] = {
    "upper_colour": None,
    "lower_colour": None,
    "upper_type": ("shirt", "t_shirt", "kameez", "kurta", "jacket", "sweater", "coat", "abaya", "other"),
    "lower_type": ("trousers", "jeans", "shalwar", "skirt", "shorts", "covered_by_outer", "other"),
    "outer_layer": ("none", "jacket", "coat", "shawl", "dupatta", "chador", "abaya", "other"),
    "head_covering": ("none", "cap", "hijab", "scarf", "turban", "other"),
    "carried_item": ("none", "backpack", "handbag", "bag", "laptop", "other"),
    "coverage_level": COVERAGE_LEVELS,
}

# ``not_a_person`` marks a detector mistake: at least one side is an object such as a hydrant. New
# answers go at the end, so the order a reviewer has learnt does not change.
IDENTITY_PAIR_JUDGEMENTS = ("same", "different", "cannot_tell", "bad_tracklet", "not_a_person")
PRODUCERS = ("human", "model", "rule", "dataset")

PSEUDONYM_RE = re.compile(r"^[A-Za-z][A-Za-z0-9_.:-]{0,63}$")
TRACKLET_RE = re.compile(r"^[^:\s]+:[^:\s]+:\d+$")  # camera:local_track:start_frame
SOURCE_KEYS = ("video_id", "clip_id", "tracklet_id", "dataset_item")
N_KEYPOINTS = 17

# One entry per schema change: version, date, what changed, how older files are read.
MIGRATIONS: list[dict[str, str]] = [
    {"version": "0.1", "date": "2026-11-09", "change": "First version.", "reading_older_files": "Not applicable."},
]


class LabelError(ValueError):
    """A label or mapping does not fit the schema. The message names the field and the fix."""


def concealing_attire(coverage_level: str) -> bool:
    """The evaluation stratum. True for full coverage. For reporting only, never for decisions."""
    if coverage_level not in COVERAGE_LEVELS:
        raise LabelError(f"coverage_level {coverage_level!r} is not one of {COVERAGE_LEVELS}")
    return coverage_level == "full"


def label_severity(runtime_severity: str) -> Optional[str]:
    """The label severity that a runtime severity is compared against."""
    if runtime_severity not in RUNTIME_SEVERITY_TO_LABEL:
        raise LabelError(f"unknown runtime severity {runtime_severity!r}")
    return RUNTIME_SEVERITY_TO_LABEL[runtime_severity]


def _box(value: Any, where: str) -> None:
    if not (isinstance(value, (list, tuple)) and len(value) == 4 and all(isinstance(v, (int, float)) for v in value)):
        raise LabelError(f"{where}: bbox must be four numbers [x1, y1, x2, y2]")
    if value[2] <= value[0] or value[3] <= value[1]:
        raise LabelError(f"{where}: bbox has x2 <= x1 or y2 <= y1")


def _pseudonym(value: Any, where: str, field: str = "identity") -> None:
    if not isinstance(value, str) or not PSEUDONYM_RE.match(value):
        raise LabelError(f"{where}: {field} must be a pseudonymous id such as P17, got {value!r}")


def _source(src: Any, where: str, need_range: bool = False) -> dict[str, Any]:
    """Check a reference to what a label was taken from."""
    if not isinstance(src, dict) or not any(src.get(k) for k in SOURCE_KEYS):
        raise LabelError(f"{where}: source must name at least one of {SOURCE_KEYS}")
    tid = src.get("tracklet_id")
    if tid is not None and not (isinstance(tid, str) and TRACKLET_RE.match(tid)):
        raise LabelError(f"{where}: tracklet_id must look like camera:local_track:start_frame, got {tid!r}")
    for a, b in (("start_frame", "end_frame"), ("start_s", "end_s")):
        if src.get(a) is not None and src.get(b) is not None and float(src[b]) < float(src[a]):
            raise LabelError(f"{where}: source {b} is before {a}")
    for k in ("frame", "start_frame", "end_frame", "start_s", "end_s"):
        if src.get(k) is not None and (not isinstance(src[k], (int, float)) or src[k] < 0):
            raise LabelError(f"{where}: source {k} must be a non-negative number")
    if need_range:
        has_frames = src.get("start_frame") is not None and src.get("end_frame") is not None
        has_seconds = src.get("start_s") is not None and src.get("end_s") is not None
        if not (has_frames or has_seconds or tid or src.get("clip_id") or src.get("dataset_item")):
            raise LabelError(f"{where}: an event label needs a range (start and end frame or seconds), a clip or a tracklet")
    return src


def validate_label(rec: dict[str, Any], where: str = "label") -> None:
    """Check one label record against the schema and raise ``LabelError`` on the first problem."""
    kind = rec.get("type")
    if kind not in LABEL_TYPES:
        raise LabelError(f"{where}: unknown label type {kind!r}; expected one of {LABEL_TYPES}")
    version = str(rec.get("schema_version", SCHEMA_VERSION))
    if version not in {m["version"] for m in MIGRATIONS}:
        raise LabelError(f"{where}: unknown schema_version {version!r}")
    prod = rec.get("produced_by")
    if prod is not None and (not isinstance(prod, dict) or prod.get("kind") not in PRODUCERS):
        raise LabelError(f"{where}: produced_by.kind must be one of {PRODUCERS}")

    if kind == "identity_pair":
        _source(rec.get("a"), f"{where} side a")
        _source(rec.get("b"), f"{where} side b")
        if rec.get("judgement") not in IDENTITY_PAIR_JUDGEMENTS:
            raise LabelError(f"{where}: judgement must be one of {IDENTITY_PAIR_JUDGEMENTS}")
        return
    if kind == "search_query":
        if not str(rec.get("text", "")).strip():
            raise LabelError(f"{where}: search_query text is empty")
        window = rec.get("window")
        if not isinstance(window, dict) or not ({"ts_from", "ts_to"} <= set(window) or window.get("camera_ids")):
            raise LabelError(f"{where}: search_query needs a window with ts_from and ts_to, or camera_ids")
        ids = rec.get("positive_identities") or []
        srcs = rec.get("positive_sources") or []
        for pid in ids:
            _pseudonym(pid, where, "positive identity")
        for i, s in enumerate(srcs):
            _source(s, f"{where} positive {i}")
        if not ids and not srcs and rec.get("no_match") is not True:
            raise LabelError(f"{where}: search_query needs positives, or no_match: true for a query that should abstain")
        return

    _source(rec.get("source"), where, need_range=(kind == "anomaly"))
    if kind in ("person_box", "track", "pose", "object"):
        _box(rec.get("bbox"), where)
    if kind == "track" and not isinstance(rec.get("track_id"), (int, str)):
        raise LabelError(f"{where}: a track label needs a track_id")
    if kind == "pose":
        kps = rec.get("keypoints")
        if not (isinstance(kps, list) and len(kps) == N_KEYPOINTS and all(isinstance(k, (list, tuple)) and len(k) == 3 for k in kps)):
            raise LabelError(f"{where}: pose needs {N_KEYPOINTS} COCO keypoints, each [x, y, confidence]")
    if kind == "object" and rec.get("object_class") not in OBJECT_CLASSES:
        raise LabelError(f"{where}: object_class must be one of {OBJECT_CLASSES}")
    if kind == "identity":
        _pseudonym(rec.get("identity"), where)
        if rec.get("outfit_id") is not None and not isinstance(rec["outfit_id"], (str, int)):
            raise LabelError(f"{where}: outfit_id must be a string or integer")
    if kind == "tracklet_purity":
        if not rec["source"].get("tracklet_id"):
            raise LabelError(f"{where}: tracklet_purity needs source.tracklet_id")
        if not isinstance(rec.get("pure"), bool):
            raise LabelError(f"{where}: pure must be true or false")
        if not rec["pure"] and not (isinstance(rec.get("switch_frames"), list) and rec["switch_frames"]):
            raise LabelError(f"{where}: an impure tracklet needs switch_frames, the frames where the person changes")
    if kind == "attributes":
        attrs = rec.get("attributes")
        if not isinstance(attrs, dict) or not attrs:
            raise LabelError(f"{where}: attributes must be a non-empty mapping")
        for key, value in attrs.items():
            if key not in ATTRIBUTES:
                raise LabelError(f"{where}: unknown attribute {key!r}; expected one of {sorted(ATTRIBUTES)}")
            allowed = ATTRIBUTES[key]
            if allowed is not None and value not in allowed:
                raise LabelError(f"{where}: attribute {key}={value!r} is not one of {allowed}")
    if kind == "anomaly":
        cls = rec.get("class")
        if cls != NORMAL and cls not in ANOMALY_CLASSES:
            raise LabelError(f"{where}: unknown anomaly class {cls!r}; expected one of {sorted(ANOMALY_CLASSES)} or {NORMAL!r}")
        if cls == NORMAL:
            if rec.get("severity") is not None:
                raise LabelError(f"{where}: a normal range has no severity")
        elif rec.get("severity") not in SEVERITY:
            raise LabelError(f"{where}: severity must be one of {SEVERITY}")
        for tid in rec.get("actor_tracklets") or []:
            if not TRACKLET_RE.match(str(tid)):
                raise LabelError(f"{where}: actor tracklet {tid!r} is not camera:local_track:start_frame")
        if rec.get("operator_name") is not None and cls != "unknown":
            raise LabelError(f"{where}: operator_name names an unknown cluster, so it needs class unknown")
    if kind == "description":
        if not str(rec.get("text", "")).strip():
            raise LabelError(f"{where}: description text is empty")
        src = rec["source"]
        if not (src.get("tracklet_id") or src.get("dataset_item") or src.get("bbox") is not None):
            raise LabelError(f"{where}: a description must point at the person it describes: a tracklet, a dataset "
                             "image, or a frame with a bbox")
        if src.get("bbox") is not None:
            _box(src["bbox"], where)
        if not isinstance(prod, dict):
            raise LabelError(f"{where}: a description must say who wrote it in produced_by")


def read_label_file(path: str | Path) -> list[dict[str, Any]]:
    """Read a JSON Lines or JSON list label file."""
    p = Path(path)
    text = p.read_text(encoding="utf-8")
    if p.suffix.lower() == ".jsonl":
        return [json.loads(line) for line in text.splitlines() if line.strip()]
    data = json.loads(text)
    return data if isinstance(data, list) else data.get("labels", [])


def validate_label_file(path: str | Path) -> int:
    """Validate every record in a label file. Returns the count; raises on the first bad record."""
    rows = read_label_file(path)
    for i, rec in enumerate(rows):
        validate_label(rec, f"{Path(path).name} record {i}")
    return len(rows)


@dataclass
class DatasetMapping:
    dataset: str
    schema_version: str
    provides: list[str]
    anomaly_classes: dict[str, str]
    attributes: dict[str, dict[str, str]]
    identity: dict[str, Any]
    raw: dict[str, Any]

    def map_anomaly(self, source_class: str) -> str:
        """Schema class for a source class; raises when the mapping does not cover it."""
        if source_class not in self.anomaly_classes:
            raise LabelError(f"{self.dataset}: source class {source_class!r} has no entry in the mapping")
        return self.anomaly_classes[source_class]


def validate_mapping(raw: dict[str, Any], where: str = "mapping") -> DatasetMapping:
    """Check a dataset mapping file against the schema and return it parsed."""
    if not isinstance(raw, dict):
        raise LabelError(f"{where}: a mapping must be a YAML mapping")
    for key in ("dataset", "schema_version", "provides"):
        if key not in raw:
            raise LabelError(f"{where}: missing required field {key!r}")
    if str(raw["schema_version"]) != SCHEMA_VERSION:
        raise LabelError(f"{where}: written for schema {raw['schema_version']!r}, current is {SCHEMA_VERSION!r}; "
                         "update the mapping and see MIGRATIONS in parallax/core/labels.py")
    provides = list(raw["provides"] or [])
    unknown = [t for t in provides if t not in LABEL_TYPES]
    if not provides or unknown:
        raise LabelError(f"{where}: provides must list label types from {LABEL_TYPES}; unknown: {unknown}")
    classes = {str(k): str(v) for k, v in (raw.get("anomaly_classes") or {}).items()}
    if "anomaly" in provides and not classes:
        raise LabelError(f"{where}: provides anomaly but anomaly_classes is empty")
    for src, dst in classes.items():
        if dst not in ANOMALY_CLASSES and dst not in NON_ANOMALY_TARGETS:
            raise LabelError(f"{where}: source class {src!r} maps to unknown class {dst!r}; expected one of "
                             f"{sorted(ANOMALY_CLASSES) + list(NON_ANOMALY_TARGETS)}")
    attrs: dict[str, dict[str, str]] = {}
    for name, table in (raw.get("attributes") or {}).items():
        if name not in ATTRIBUTES:
            raise LabelError(f"{where}: unknown attribute {name!r}")
        allowed = ATTRIBUTES[name]
        table = {str(k): str(v) for k, v in (table or {}).items()}
        bad = [v for v in table.values() if allowed is not None and v not in allowed]
        if bad:
            raise LabelError(f"{where}: attribute {name} maps to values {bad} outside {allowed}")
        attrs[name] = table
    identity = dict(raw.get("identity") or {})
    if "identity" in provides:
        prefix = str(identity.get("pseudonym_prefix", ""))
        if not prefix or not PSEUDONYM_RE.match(prefix + "1"):
            raise LabelError(f"{where}: provides identity, so identity.pseudonym_prefix must be set (for example 'CH')")
    if "description" in provides and not (raw.get("description") or {}).get("anchored_to"):
        raise LabelError(f"{where}: provides description, so description.anchored_to must say which image or "
                         "tracklet each text describes")
    return DatasetMapping(str(raw["dataset"]), str(raw["schema_version"]), provides, classes, attrs, identity, raw)


def load_mapping(path: str | Path) -> DatasetMapping:
    p = Path(path)
    return validate_mapping(yaml.safe_load(p.read_text(encoding="utf-8")) or {}, p.name)


def validate_mappings(paths: Iterable[str | Path]) -> dict[str, Optional[str]]:
    """Validate several mapping files. Returns ``{path: None}`` for a pass or the error message."""
    out: dict[str, Optional[str]] = {}
    for p in paths:
        try:
            load_mapping(p)
            out[str(p)] = None
        except (LabelError, OSError, yaml.YAMLError) as e:
            out[str(p)] = str(e)
    return out
