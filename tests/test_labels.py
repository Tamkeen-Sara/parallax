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


def test_label_file_with_unknown_class_is_rejected(tmp_path):
    good = {"type": "anomaly", "class": "fall", "severity": "high", "schema_version": SCHEMA_VERSION}
    bad = {"type": "anomaly", "class": "dancing", "severity": "low"}
    ok_file, bad_file = tmp_path / "ok.jsonl", tmp_path / "bad.jsonl"
    ok_file.write_text(json.dumps(good) + "\n")
    bad_file.write_text(json.dumps(good) + "\n" + json.dumps(bad) + "\n")
    runner = CliRunner()
    assert runner.invoke(data_app, ["validate-labels", str(ok_file)]).exit_code == 0
    res = runner.invoke(data_app, ["validate-labels", str(bad_file)])
    assert res.exit_code == 1 and "dancing" in res.output


@pytest.mark.parametrize("rec,match", [
    ({"type": "shape"}, "label type"),
    ({"type": "person_box", "bbox": [10, 10, 5, 20]}, "x2 <= x1"),
    ({"type": "identity", "identity": "Ali Khan"}, "pseudonymous"),
    ({"type": "attributes", "attributes": {"coverage_level": "mostly"}}, "coverage_level"),
    ({"type": "attributes", "attributes": {"face_shape": "round"}}, "unknown attribute"),
    ({"type": "anomaly", "class": "fall", "severity": "extreme"}, "severity"),
    ({"type": "pose", "bbox": [0, 0, 1, 1], "keypoints": [[0, 0, 1]] * 5}, "17"),
    ({"type": "anomaly", "class": "fall", "schema_version": "9.9"}, "schema_version"),
])
def test_bad_labels_are_rejected(rec, match):
    with pytest.raises(LabelError, match=match):
        validate_label(rec)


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
