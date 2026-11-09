"""The shared label schema.

Every dataset, public or campus, is mapped into these classes before any module trains or is
evaluated on it, so combining datasets never needs code changes in a module. The schema has one
version string. Any change to a class list bumps the version and adds an entry to ``MIGRATIONS``
that says what changed and how older label files are read.

Label types:

* ``person_box``: a person bounding box ``[x1, y1, x2, y2]`` in pixels on one frame.
* ``track``: a person box that also carries a track id within one clip.
* ``pose``: COCO-17 keypoints, each ``[x, y, confidence]``.
* ``identity``: a pseudonymous id for one person across cameras and days. Never a name.
* ``attributes``: clothing attributes, including ``outer_layer`` and ``coverage_level``.
* ``anomaly``: an event class with severity and a frame or time range.
* ``description``: free text that describes a person for search.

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

LABEL_TYPES = ("person_box", "track", "pose", "identity", "attributes", "anomaly", "description")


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

# Values a mapping may use for source classes that are not anomalies or are dropped on purpose.
NON_ANOMALY_TARGETS = ("normal", "ignore")

SEVERITY = ("low", "medium", "high")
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

PSEUDONYM_RE = re.compile(r"^[A-Za-z][A-Za-z0-9_.:-]{0,63}$")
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


def _box(value: Any, where: str) -> None:
    if not (isinstance(value, (list, tuple)) and len(value) == 4 and all(isinstance(v, (int, float)) for v in value)):
        raise LabelError(f"{where}: bbox must be four numbers [x1, y1, x2, y2]")
    if value[2] <= value[0] or value[3] <= value[1]:
        raise LabelError(f"{where}: bbox has x2 <= x1 or y2 <= y1")


def validate_label(rec: dict[str, Any], where: str = "label") -> None:
    """Check one label record against the schema and raise ``LabelError`` on the first problem."""
    kind = rec.get("type")
    if kind not in LABEL_TYPES:
        raise LabelError(f"{where}: unknown label type {kind!r}; expected one of {LABEL_TYPES}")
    version = str(rec.get("schema_version", SCHEMA_VERSION))
    if version not in {m["version"] for m in MIGRATIONS}:
        raise LabelError(f"{where}: unknown schema_version {version!r}")
    if kind in ("person_box", "track", "pose"):
        _box(rec.get("bbox"), where)
    if kind == "track" and not isinstance(rec.get("track_id"), (int, str)):
        raise LabelError(f"{where}: a track label needs a track_id")
    if kind == "pose":
        kps = rec.get("keypoints")
        if not (isinstance(kps, list) and len(kps) == N_KEYPOINTS and all(isinstance(k, (list, tuple)) and len(k) == 3 for k in kps)):
            raise LabelError(f"{where}: pose needs {N_KEYPOINTS} COCO keypoints, each [x, y, confidence]")
    if kind == "identity":
        pid = rec.get("identity")
        if not isinstance(pid, str) or not PSEUDONYM_RE.match(pid):
            raise LabelError(f"{where}: identity must be a pseudonymous id such as P17, got {pid!r}")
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
        if cls not in ANOMALY_CLASSES:
            raise LabelError(f"{where}: unknown anomaly class {cls!r}; expected one of {sorted(ANOMALY_CLASSES)}")
        if rec.get("severity") is not None and rec["severity"] not in SEVERITY:
            raise LabelError(f"{where}: severity {rec['severity']!r} is not one of {SEVERITY}")
    if kind == "description" and not str(rec.get("text", "")).strip():
        raise LabelError(f"{where}: description text is empty")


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
