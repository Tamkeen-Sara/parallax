"""The committed CVAT label menu must match the label schema, so annotators and the store never disagree."""

from __future__ import annotations

import json
from pathlib import Path

from parallax.core.labels import OBJECT_CLASSES
from parallax.pipelines.annotation.cvat import ID_ATTRIBUTE
from parallax.pipelines.annotation.cvat_labels import VISIBILITY, cvat_labels

COMMITTED = Path(__file__).resolve().parents[1] / "configs" / "annotation" / "cvat" / "person_track.json"


def test_committed_menu_is_the_generated_one():
    assert json.loads(COMMITTED.read_text(encoding="utf-8")) == cvat_labels(), "regenerate with python -m parallax.pipelines.annotation.cvat_labels"


def test_menu_uses_schema_values_and_no_free_text_except_the_hidden_track_id():
    labels = {lab["name"]: lab for lab in cvat_labels()}
    obj = {a["name"]: a for a in labels["object"]["attributes"]}
    assert tuple(obj["object_class"]["values"]) == OBJECT_CLASSES
    person = {a["name"]: a for a in labels["person"]["attributes"]}
    assert tuple(person["visibility"]["values"]) == VISIBILITY
    free_text = [a["name"] for lab in labels.values() for a in lab["attributes"] if a["input_type"] == "text"]
    assert free_text == [ID_ATTRIBUTE]
