"""The label schema, dataset mappings, and the rule that decision code never reads concealing_attire."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from parallax.cli.data_cmd import data_app
from parallax.core.labels import (
    ANOMALY_CLASSES,
    SCHEMA_VERSION,
    LabelError,
    concealing_attire,
    load_mapping,
    validate_label,
    validate_mapping,
)

ROOT = Path(__file__).resolve().parents[1]
MAPPINGS = sorted((ROOT / "configs" / "data" / "mappings").glob("*.yaml"))
REQUIRED = {"chirla", "cuhk_avenue", "le2i_fall", "ur_fall", "rstpreid", "market1501", "celeb_reid"}


def test_every_required_dataset_has_a_valid_mapping():
    names = {load_mapping(p).dataset for p in MAPPINGS}
    assert REQUIRED <= names


def test_cli_validates_all_mappings(monkeypatch):
    monkeypatch.chdir(ROOT)
    res = CliRunner().invoke(data_app, ["validate-mapping"])
    assert res.exit_code == 0, res.output
    assert f"{len(MAPPINGS)} of {len(MAPPINGS)} mappings valid" in res.output


SRC = {"video_id": "v1", "start_frame": 10, "end_frame": 40}
TRK = {"tracklet_id": "cam01:7:120"}


def test_label_file_with_unknown_class_is_rejected(tmp_path):
    good = {"type": "anomaly", "class": "fall", "severity": "high", "source": SRC, "schema_version": SCHEMA_VERSION}
    bad = {"type": "anomaly", "class": "dancing", "severity": "low", "source": SRC}
    ok_file, bad_file = tmp_path / "ok.jsonl", tmp_path / "bad.jsonl"
    ok_file.write_text(json.dumps(good) + "\n")
    bad_file.write_text(json.dumps(good) + "\n" + json.dumps(bad) + "\n")
    runner = CliRunner()
    assert runner.invoke(data_app, ["validate-labels", str(ok_file)]).exit_code == 0
    res = runner.invoke(data_app, ["validate-labels", str(bad_file)])
    assert res.exit_code == 1 and "dancing" in res.output


@pytest.mark.parametrize("rec,match", [
    ({"type": "shape"}, "label type"),
    ({"type": "person_box", "bbox": [0, 0, 5, 5]}, "source"),
    ({"type": "person_box", "bbox": [10, 10, 5, 20], "source": SRC}, "x2 <= x1"),
    ({"type": "identity", "identity": "Ali Khan", "source": TRK}, "pseudonymous"),
    ({"type": "attributes", "attributes": {"coverage_level": "mostly"}, "source": TRK}, "coverage_level"),
    ({"type": "attributes", "attributes": {"face_shape": "round"}, "source": TRK}, "unknown attribute"),
    ({"type": "anomaly", "class": "fall", "severity": "extreme", "source": SRC}, "severity"),
    ({"type": "anomaly", "class": "normal", "severity": "low", "source": SRC}, "normal range"),
    ({"type": "anomaly", "class": "fall", "severity": "high", "source": {"video_id": "v1"}}, "range"),
    ({"type": "anomaly", "class": "fall", "severity": "high", "source": SRC, "operator_name": "x"}, "unknown cluster"),
    ({"type": "pose", "bbox": [0, 0, 1, 1], "keypoints": [[0, 0, 1]] * 5, "source": SRC}, "17"),
    ({"type": "anomaly", "class": "fall", "source": SRC, "schema_version": "9.9"}, "schema_version"),
    ({"type": "object", "bbox": [0, 0, 5, 5], "object_class": "umbrella", "source": SRC}, "object_class"),
    ({"type": "identity_pair", "a": TRK, "b": TRK, "judgement": "maybe"}, "judgement"),
    ({"type": "tracklet_purity", "source": TRK, "pure": False}, "switch_frames"),
    ({"type": "tracklet_purity", "source": {"tracklet_id": "cam01-7"}, "pure": True}, "camera:local_track"),
    ({"type": "description", "text": "red shirt", "source": {"video_id": "v1"},
      "produced_by": {"kind": "human"}}, "point at the person"),
    ({"type": "description", "text": "red shirt", "source": TRK}, "who wrote it"),
    ({"type": "search_query", "text": "black abaya", "window": {"ts_from": 0, "ts_to": 10}}, "positives"),
    ({"type": "search_query", "text": "black abaya", "positive_identities": ["P3"]}, "window"),
])
def test_bad_labels_are_rejected(rec, match):
    with pytest.raises(LabelError, match=match):
        validate_label(rec)


@pytest.mark.parametrize("rec", [
    {"type": "anomaly", "class": "normal", "source": SRC},
    {"type": "anomaly", "class": "unknown", "severity": "medium", "source": SRC, "cluster_id": 4, "operator_name": "cleaning"},
    {"type": "anomaly", "class": "abandoned_object", "severity": "high", "source": SRC, "actor_tracklets": ["cam01:7:120"]},
    {"type": "object", "bbox": [0, 0, 5, 5], "object_class": "backpack", "source": SRC, "owner_tracklet": "cam01:7:120"},
    {"type": "identity", "identity": "P17", "outfit_id": "winter_coat", "source": TRK},
    {"type": "identity_pair", "a": TRK, "b": {"tracklet_id": "cam03:2:900"}, "judgement": "cannot_tell"},
    {"type": "identity_pair", "a": TRK, "b": {"tracklet_id": "cam03:2:901"}, "judgement": "not_a_person"},
    {"type": "tracklet_purity", "source": TRK, "pure": False, "switch_frames": [180]},
    {"type": "description", "text": "woman in a black abaya with a brown handbag", "source": {"dataset_item": "rstpreid/0001.jpg"},
     "produced_by": {"kind": "dataset", "name": "rstpreid"}},
    {"type": "description", "text": "man in white shalwar kameez", "source": {"video_id": "v1", "frame": 3, "bbox": [1, 1, 9, 20]},
     "produced_by": {"kind": "model", "name": "qwen3-vl"}},
    {"type": "search_query", "text": "black abaya near F08", "window": {"camera_ids": ["F08"]}, "positive_identities": ["P3"]},
    {"type": "search_query", "text": "person on the roof", "window": {"ts_from": 0, "ts_to": 10}, "no_match": True},
])
def test_good_labels_pass(rec):
    validate_label(rec)


def test_runtime_severity_table_covers_every_runtime_level():
    from parallax.core.labels import RUNTIME_SEVERITY_TO_LABEL, label_severity
    from parallax.core.schemas import Severity

    assert {s.value for s in Severity} == set(RUNTIME_SEVERITY_TO_LABEL)
    assert label_severity("critical") == "high" and label_severity("info") is None


def test_description_mapping_must_say_what_text_is_anchored_to():
    raw = {"dataset": "x", "schema_version": SCHEMA_VERSION, "provides": ["description"]}
    with pytest.raises(LabelError, match="anchored_to"):
        validate_mapping(raw)
    raw["description"] = {"anchored_to": "img_path"}
    validate_mapping(raw)


def test_mapping_to_an_unknown_class_is_rejected():
    raw = {"dataset": "x", "schema_version": SCHEMA_VERSION, "provides": ["anomaly"], "anomaly_classes": {"a": "explosion"}}
    with pytest.raises(LabelError, match="explosion"):
        validate_mapping(raw)
    raw["anomaly_classes"] = {"a": "fall", "b": "normal"}
    assert validate_mapping(raw).map_anomaly("a") == "fall"


def test_scene_dependent_flags_and_stratum():
    assert not ANOMALY_CLASSES["fall"].scene_dependent and ANOMALY_CLASSES["running"].scene_dependent
    assert concealing_attire("full") and not concealing_attire("partial")


# Folders whose code makes decisions. Evaluation code and the schema itself may read the stratum.
DECISION_CODE = ["parallax/modules", "parallax/live", "parallax/perception", "parallax/orchestrator",
                 "parallax/api", "parallax/core"]
ALLOWED = {"parallax/core/labels.py"}


def test_decision_code_never_reads_concealing_attire():
    hits = []
    for folder in DECISION_CODE:
        for p in (ROOT / folder).rglob("*.py"):
            rel = p.relative_to(ROOT).as_posix()
            if rel in ALLOWED:
                continue
            if "concealing_attire" in p.read_text(encoding="utf-8"):
                hits.append(rel)
    assert not hits, f"decision code reads the concealing_attire stratum: {hits}"
