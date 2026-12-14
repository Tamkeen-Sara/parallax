"""Phase A P4 in the web app: label releases with the models trained on them, and pipeline quality."""

from __future__ import annotations

import json

from fastapi.testclient import TestClient

from parallax.api.app import create_app
from parallax.core.config import Settings
from parallax.core.context import Context


def _ctx(tmp_path) -> Context:
    s = Settings(site="label_test", data_class="public", strict_models=False,
                 store={"url": f"sqlite:///{tmp_path}/p.db", "evidence_dir": str(tmp_path / "e"),
                        "eventlog_path": str(tmp_path / "l.jsonl"), "artifacts_dir": str(tmp_path / "a")})
    return Context.from_settings(s)


def test_releases_list_their_counts_datasheet_and_the_models_trained_on_them(tmp_path, monkeypatch):
    ctx = _ctx(tmp_path)
    rel = tmp_path / "rel"
    rel.mkdir()
    (rel / "datasheet.json").write_text(json.dumps({"release_id": "r-abc", "motivation": "test"}))
    ctx.store.put("dataset_release", "r-abc", {"release_id": "r-abc", "name": "meva_a_falls", "purpose": "fall proposals", "dir": str(rel),
                                                 "counts": {"admitted": 3, "clips": 12}, "allows_public_release": False, "stages": {"gate": {}}}, ts=2.0)
    ctx.store.put("dataset_release", "meva_a_falls@working", {"release_id": "meva_a_falls@working", "name": "meva_a_falls"}, ts=3.0)
    monkeypatch.setattr(ctx.registry, "list", lambda: {"anomaly/fall": {"production": "v2", "versions": {"v2": {"path": "anomaly/fall/v2", "name": "fall"}}}})
    man = tmp_path / "a" / "anomaly" / "fall" / "v2"
    man.mkdir(parents=True)
    (man / "manifest.json").write_text(json.dumps({"training": {"datasets": [{"name": "meva_a_falls", "release_id": "r-abc"}]}}))
    client = TestClient(create_app(ctx, start_live=False))
    out = client.get("/api/label/releases").json()["releases"]
    assert [r["release_id"] for r in out] == ["meva_a_falls@working", "r-abc"] and out[0]["working"] is True
    done = out[1]
    assert done["counts"]["clips"] == 12 and done["allows_public_release"] is False
    assert done["models"] == [{"key": "anomaly/fall", "version": "v2", "name": "fall", "production": True}]
    one = client.get("/api/label/releases/r-abc").json()
    assert one["datasheet"]["motivation"] == "test"
    assert client.get("/api/label/releases/nope").status_code == 404


def test_quality_reports_the_engine_measurements_and_that_the_retraining_loop_has_not_run(tmp_path, monkeypatch):
    from parallax.api import label_routes

    ctx = _ctx(tmp_path)
    f = tmp_path / "annotation_engine.json"
    f.write_text(json.dumps({"tasks": {"identity_pair": {"proposer_accuracy": 0.65, "simulated_review": True}}}))
    monkeypatch.setattr(label_routes, "ENGINE_RESULTS", f)
    q = TestClient(create_app(ctx, start_live=False)).get("/api/label/quality").json()
    assert q["engine"]["tasks"]["identity_pair"]["proposer_accuracy"] == 0.65
    assert q["retraining"] == [] and "has not run" in q["retraining_note"]
