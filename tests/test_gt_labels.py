"""Ground truth label configuration v0.2 matches the build spec (docs/gt/BUILD_SPEC.md, T1)."""

from __future__ import annotations

import json
from pathlib import Path

from parallax.pipelines.gt.labels import gt_labels

COMMITTED = Path(__file__).resolve().parents[1] / "configs" / "annotation" / "cvat" / "gt_v0_2.json"

# Written out again from the build spec, so a silent change in the module is caught here.
SPEC = {
    "person": {
        "local_id": ("text", False, None),
        "visibility": ("select", True, "visible partly_hidden mostly_hidden"),
        "posture": ("select", True, "sitting standing walking running"),
        "activity": ("select", True, "none using_phone using_laptop writing reading hand_raised talking head_down"),
        "teacher_activity": ("select", True, "none at_board writing_on_board presenting explaining"),
        "upper_garment_type": ("select", False, "unset shirt t_shirt kameez kurta jacket sweater coat other covered_by_outer cannot_see"),
        "lower_garment_type": ("select", False, "unset trousers jeans shalwar skirt shorts other covered_by_outer cannot_see"),
        "upper_colour": ("select", False, "unset black white grey blue red green yellow orange pink purple brown beige multicolour other cannot_see"),
        "lower_colour": ("select", False, "unset black white grey blue red green yellow orange pink purple brown beige multicolour other cannot_see"),
        "outer_layer": ("select", False, "unset none jacket coat shawl dupatta chador abaya other"),
        "head_covering": ("select", False, "unset none cap hijab scarf turban other cannot_see"),
        "face_covering": ("select", False, "unset none partial full cannot_see"),
        "carried_item": ("select", False, "unset none backpack handbag bag laptop other"),
        "description": ("text", False, None),
    },
    "object": {"object_class": ("select", False, "bag backpack laptop"), "owner_local_id": ("text", False, None)},
    "ignore": {},
    "scene": {"room_state": ("select", None, "class_in_progress break empty other_activity"), "lighting": ("select", None, "normal low backlit mixed"),
              "quality": ("select", None, "none blur glare heavy_compression freeze")},
    "notable": {"end_seconds": ("number", None, None), "family": ("select", None, "safety movement object policy other"), "note": ("text", None, None)},
}
TYPES = {"person": "rectangle", "object": "rectangle", "ignore": "rectangle", "scene": "tag", "notable": "tag"}
FORBIDDEN = {"footwear", "glasses", "gender", "perceived_gender", "role", "keypoints"}


def test_committed_file_is_the_generated_one():
    assert json.loads(COMMITTED.read_text(encoding="utf-8")) == gt_labels(), "regenerate with python -m parallax.pipelines.gt.labels"


def test_labels_and_attributes_match_the_spec():
    labels = {lab["name"]: lab for lab in gt_labels()}
    assert set(labels) == set(SPEC)
    for name, attrs in SPEC.items():
        assert labels[name]["type"] == TYPES[name]
        got = {a["name"]: a for a in labels[name]["attributes"]}
        assert list(got) == list(attrs), name
        for attr, (kind, mutable, values) in attrs.items():
            assert got[attr]["input_type"] == kind, (name, attr)
            if mutable is not None:
                assert got[attr]["mutable"] is mutable, (name, attr)
            if values:
                assert got[attr]["values"] == values.split(), (name, attr)
                assert got[attr]["default_value"] in got[attr]["values"]


def test_nothing_outside_the_plan_is_in_the_labels():
    names = {a["name"] for lab in gt_labels() for a in lab["attributes"]} | {lab["name"] for lab in gt_labels()}
    assert not names & FORBIDDEN
