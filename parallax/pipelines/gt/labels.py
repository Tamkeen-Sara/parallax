"""Ground truth label schema v0.2 as a CVAT label configuration (docs/gt/BUILD_SPEC.md, task T1).

The file configs/annotation/cvat/gt_v0_2.json is written from this module, and a test fails if the two differ, so
the labels annotators see are exactly the labels the later checks expect. Every attribute is a fixed menu except
the local id, the descriptions and the notes. Nothing here may be filled in by a model.

    python -m parallax.pipelines.gt.labels configs/annotation/cvat/gt_v0_2.json
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

SCHEMA_VERSION = "0.2"
UNSET = "unset"

VISIBILITY = ("visible", "partly_hidden", "mostly_hidden")
POSTURE = ("sitting", "standing", "walking", "running")
# Listed here in the order of the menu; the priority rule for choosing one is in the annotator guide.
ACTIVITY = ("none", "using_phone", "using_laptop", "writing", "reading", "hand_raised", "talking", "head_down")
TEACHER_ACTIVITY = ("none", "at_board", "writing_on_board", "presenting", "explaining")
UPPER_GARMENT = (UNSET, "shirt", "t_shirt", "kameez", "kurta", "jacket", "sweater", "coat", "other", "covered_by_outer", "cannot_see")
LOWER_GARMENT = (UNSET, "trousers", "jeans", "shalwar", "skirt", "shorts", "other", "covered_by_outer", "cannot_see")
COLOURS = (UNSET, "black", "white", "grey", "blue", "red", "green", "yellow", "orange", "pink", "purple", "brown", "beige", "multicolour", "other", "cannot_see")
OUTER_LAYER = (UNSET, "none", "jacket", "coat", "shawl", "dupatta", "chador", "abaya", "other")
HEAD_COVERING = (UNSET, "none", "cap", "hijab", "scarf", "turban", "other", "cannot_see")
FACE_COVERING = (UNSET, "none", "partial", "full", "cannot_see")
CARRIED_ITEM = (UNSET, "none", "backpack", "handbag", "bag", "laptop", "other")
OBJECT_CLASS = ("bag", "backpack", "laptop")
ROOM_STATE = ("class_in_progress", "break", "empty", "other_activity")
LIGHTING = ("normal", "low", "backlit", "mixed")
QUALITY = ("none", "blur", "glare", "heavy_compression", "freeze")
NOTABLE_FAMILY = ("safety", "movement", "object", "policy", "other")


def _select(name: str, values: tuple[str, ...], mutable: bool, default: str | None = None) -> dict:
    return {"name": name, "mutable": mutable, "input_type": "select", "default_value": default or values[0], "values": list(values)}


def _text(name: str, mutable: bool = False) -> dict:
    return {"name": name, "mutable": mutable, "input_type": "text", "default_value": "", "values": [""]}


def _number(name: str, low: int, high: int, step: int) -> dict:
    # CVAT's number attribute holds its minimum, maximum and step in `values`.
    return {"name": name, "mutable": False, "input_type": "number", "default_value": str(low), "values": [str(low), str(high), str(step)]}


def gt_labels() -> list[dict]:
    """The five labels of schema v0.2, in the JSON form of CVAT's raw label constructor."""
    person = [
        _text("local_id"),
        _select("visibility", VISIBILITY, True),
        _select("posture", POSTURE, True),
        _select("activity", ACTIVITY, True),
        _select("teacher_activity", TEACHER_ACTIVITY, True),
        _select("upper_garment_type", UPPER_GARMENT, False),
        _select("lower_garment_type", LOWER_GARMENT, False),
        _select("upper_colour", COLOURS, False),
        _select("lower_colour", COLOURS, False),
        _select("outer_layer", OUTER_LAYER, False),
        _select("head_covering", HEAD_COVERING, False),
        _select("face_covering", FACE_COVERING, False),
        _select("carried_item", CARRIED_ITEM, False),
        _text("description"),
    ]
    return [
        {"name": "person", "color": "#2f6fdb", "type": "rectangle", "attributes": person},
        {"name": "object", "color": "#d98c1f", "type": "rectangle", "attributes": [_select("object_class", OBJECT_CLASS, False), _text("owner_local_id")]},
        {"name": "ignore", "color": "#8a8a8a", "type": "rectangle", "attributes": []},
        {"name": "scene", "color": "#3b8f5a", "type": "tag", "attributes": [
            _select("room_state", ROOM_STATE, True), _select("lighting", LIGHTING, True), _select("quality", QUALITY, True)]},
        {"name": "notable", "color": "#c0392b", "type": "tag", "attributes": [
            _number("end_seconds", 0, 100000, 1), _select("family", NOTABLE_FAMILY, True, "other"), _text("note", True)]},
    ]


def label_names() -> list[str]:
    return [label["name"] for label in gt_labels()]


def main() -> int:
    out = Path(sys.argv[1] if len(sys.argv) > 1 else "configs/annotation/cvat/gt_v0_2.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(gt_labels(), indent=2) + "\n", encoding="utf-8")
    print(f"wrote {out} (ground truth label schema {SCHEMA_VERSION})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
