"""Automatic annotation (parallax annotate auto): video in, every label type out. CPU only, no network.

The footage is the synthetic demo rendered into a temporary folder, with its ground truth boxes as
the detector. These tests check behaviour of the pipeline (schema, provenance, separation of
machine and human labels, the egress and footage guards), not the accuracy of any model.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest
import yaml
from typer.testing import CliRunner

from parallax.core.config import Settings, StoreConfig
from parallax.core.context import Context
from parallax.core.footage import FootageWriteRefused
from parallax.core.labels import LABEL_TYPES, validate_label_file
from parallax.orchestrator.llm import EgressRefused
from parallax.pipelines.annotation.auto import AutoOptions, collect_human_labels, run_auto
from parallax.pipelines.annotation.engine import submit_review
from parallax.pipelines.annotation.spec import load_spec
from parallax.pipelines.annotation.study import items_of

ROOT = Path(__file__).resolve().parents[1]


def write_site(tmp: Path, videos: list[Path], data_class: str) -> Path:
    cams = []
    for v in sorted(videos):
        cam = v.stem.split("_")[0]
        cams.append({"camera_id": cam, "name": cam, "site": "demo", "source": str(v)})
    site = {"site": "auto-test", "strict_models": False, "data_class": data_class, "cameras": cams,
            "perception": {"detector": "sidecar", "pose": "sidecar", "sample_fps": 5, "min_person_height": 40},
            "reid": {"embedder": "histogram"}}
    p = tmp / "site.yaml"
    p.write_text(yaml.safe_dump(site), encoding="utf-8")
    return p


@pytest.fixture(scope="module")
def footage() -> list[Path]:
    """The day one demo videos. They are rendered once into data/demo/videos, as test_e2e_demo does."""
    vids = ROOT / "data/demo/videos"
    if not (vids / "index.json").exists():
        from parallax.demo.synthetic import generate

        generate(vids)
    return sorted(vids.glob("*20260901*.mp4"))


@pytest.fixture(scope="module")
def demo_run(tmp_path_factory, footage):
    tmp = tmp_path_factory.mktemp("auto")
    site = write_site(tmp, footage, "public")
    out = tmp / "out"
    manifest = run_auto(AutoOptions(site=str(site), out=out, max_frames=400))
    return tmp, site, out, manifest


def read_all(out: Path, folder: str) -> dict[str, list[dict]]:
    res = {}
    for p in sorted((out / "labels" / folder).glob("*.jsonl")):
        res[p.stem] = [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]
    return res


def test_every_label_file_validates_and_hashes_match(demo_run):
    _, _, out, manifest = demo_run
    assert manifest["frames_processed"] > 0
    for rel, info in manifest["files"].items():
        if rel.startswith("labels/"):
            assert validate_label_file(out / rel) == info["count"]
    import hashlib

    for rel, info in manifest["files"].items():
        assert hashlib.sha256((out / rel).read_bytes()).hexdigest() == info["sha256"]
    # The main label types are all present on the demo footage.
    present = set(read_all(out, "machine"))
    assert {"person_box", "track", "pose", "identity", "tracklet_purity", "attributes", "description",
            "identity_pair", "anomaly"} <= present
    assert present <= set(LABEL_TYPES)


def test_ids_are_pseudonymous_and_no_ground_truth_leaks(demo_run):
    _, _, out, _ = demo_run
    labels = read_all(out, "machine")
    for lab in labels["identity"]:
        assert re.fullmatch(r"P\d+", lab["identity"])
    text = "".join(p.read_text(encoding="utf-8") for p in (out / "labels").rglob("*.jsonl"))
    assert "gt_identity" not in text and "P_A" not in text


def test_every_label_has_provenance_and_status(demo_run):
    _, _, out, _ = demo_run
    records = {json.loads(line)["record_id"] for line in (out / "event_records.jsonl").read_text(encoding="utf-8").splitlines()}
    for rows in read_all(out, "machine").values():
        for lab in rows:
            assert lab["event_record_id"] in records
            assert lab["status"] in ("auto", "proposed")
            assert lab["produced_by"]["kind"] in ("model", "rule", "dataset") and lab["produced_by"]["name"]
            assert lab["produced_by"]["version"]


def test_anomaly_labels_are_never_final(demo_run):
    _, _, out, _ = demo_run
    anomalies = read_all(out, "machine")["anomaly"]
    assert anomalies and all(a["status"] == "proposed" for a in anomalies)


def test_skipped_steps_are_listed_with_reasons(demo_run):
    _, _, out, manifest = demo_run
    skipped = {s["item"]: s["reason"] for s in manifest["skipped"]}
    for task in ("attribute_coverage_level", "attribute_outer_layer", "search_description"):
        assert "vision language model" in skipped[task]
    assert all(reason for reason in skipped.values())
    assert manifest["event_log"]["chain_ok"] is True
    assert "detector is ground truth boxes" in manifest["models"]["stand_ins"]


def test_human_labels_are_kept_apart_from_machine_labels(demo_run, tmp_path):
    _, _, out, _ = demo_run
    assert not (out / "labels" / "human").exists()
    work = out / "work"
    # The auto run stores its rows under its site file's id, so the reviewer opens the same site.
    ctx = Context.from_settings(Settings(site="auto-test", store=StoreConfig(url=f"sqlite:///{(work / 'parallax.db').as_posix()}", evidence_dir=str(work / "evidence"),
                                                           eventlog_path=str(work / "eventlog.jsonl"), artifacts_dir=str(tmp_path / "art"))))
    spec = load_spec(ROOT / "configs/annotation/tasks/identity_pair.yaml")
    item = items_of(ctx, "identity_pair", "awaiting_review")[0]
    submit_review(ctx, spec, item["item_id"], "ann01", "edited", final_label="different", seconds=5)
    submit_review(ctx, spec, items_of(ctx, "identity_pair", "awaiting_review")[1]["item_id"], "ann01", "accepted", seconds=5, simulated=True)
    human = collect_human_labels(ctx, [spec])
    assert len(human["identity_pair"]) == 1, "a simulated review is not a person"
    lab = human["identity_pair"][0]
    assert lab["status"] == "human_final" and lab["produced_by"]["kind"] == "human" and lab["judgement"] == "different"


def test_campus_site_refuses_a_model_host_outside_the_lab(tmp_path, footage):
    site = write_site(tmp_path, footage, "campus")
    with pytest.raises(EgressRefused):
        run_auto(AutoOptions(site=str(site), out=tmp_path / "o1", vlm_base_url="https://api.example.com/v1", max_frames=5))
    # Nothing was produced before the refusal.
    assert not (tmp_path / "o1" / "manifest.json").exists()
    # A server on the lab network passes the egress check (it is not called here, there are no frames to label).
    from parallax.core.config import load_settings
    from parallax.pipelines.annotation.auto import check_models_allowed

    check_models_allowed(load_settings(site), "http://192.168.1.20:8000/v1")
    check_models_allowed(load_settings(site), "http://localhost:8000/v1")


def test_output_inside_the_footage_folder_is_refused(tmp_path, footage):
    site = write_site(tmp_path, footage, "public")
    with pytest.raises(FootageWriteRefused):
        run_auto(AutoOptions(site=str(site), out=footage[0].parent / "labels_out", footage_root=footage[0].parent, max_frames=5))
    assert not (footage[0].parent / "labels_out").exists()


def test_cli_runs_and_validate_labels_accepts_the_folder(tmp_path, footage):
    from parallax.cli.main import app

    site = write_site(tmp_path, footage, "public")
    runner = CliRunner()
    res = runner.invoke(app, ["annotate", "auto", "--site", str(site), "--out", str(tmp_path / "o"), "--max-frames", "400"])
    assert res.exit_code == 0, res.output
    res = runner.invoke(app, ["data", "validate-labels", str(tmp_path / "o" / "labels")])
    assert res.exit_code == 0 and "FAIL" not in res.output
