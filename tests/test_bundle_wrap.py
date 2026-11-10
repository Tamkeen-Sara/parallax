"""bundle wrap round trips and the bundle and train CLI sub-apps."""

from __future__ import annotations

import json
import sys
import types
from pathlib import Path

import numpy as np
import pytest
import yaml
from typer.testing import CliRunner

from parallax.cli.bundle_cmd import bundle_app
from parallax.cli.train_cmd import train_app
from parallax.core.bundle import BundleError, Registry, load_manifest
from parallax.pipelines.training.wrap import wrap

REPO = Path(__file__).resolve().parents[1]
runner = CliRunner()


def _sklearn_spec(tmp: Path, **extra) -> Path:
    from sklearn.linear_model import LogisticRegression
    import joblib

    rng = np.random.default_rng(0)
    X = rng.normal(size=(40, 6))
    y = (X[:, 0] > 0).astype(int)
    joblib.dump(LogisticRegression().fit(X, y), tmp / "fall.joblib")
    spec = {
        "module": "anomaly", "component": "fall", "name": "pose-window-fall",
        "files": {"model.joblib": "fall.joblib"},
        "io": {"features": "pose-window-v3", "window_seconds": 2.0},
        "calibration": {"threshold": 0.6, "persistence_windows": 2},
        "metrics": {"le2i": {"f1": 0.9}},
        "training": {"notebook": "parallax_m1_v3"},
        **extra,
    }
    p = tmp / "spec.yaml"
    p.write_text(yaml.safe_dump(spec))
    return p


def test_wrap_sklearn_round_trip(tmp_path):
    spec = _sklearn_spec(tmp_path)
    out, warns = wrap(spec, tmp_path / "bundle")
    assert out.suffix == ".zip" and warns == []
    m = load_manifest(tmp_path / "bundle")
    assert m["framework"] == "sklearn" and m["io"]["features"] == "pose-window-v3"
    assert json.loads((tmp_path / "bundle" / "calibration.json").read_text())["threshold"] == 0.6
    assert m["training"]["wrapped_from"].endswith("spec.yaml")
    res = Registry(tmp_path / "artifacts").import_bundle(out)
    assert res["key"] == "anomaly/fall"


def test_wrap_warns_on_missing_contract_keys_and_rejects_bad_files(tmp_path):
    spec = _sklearn_spec(tmp_path, calibration={"threshold": 0.5})
    _, warns = wrap(spec, tmp_path / "b1")
    assert any("persistence_windows" in w for w in warns)
    (tmp_path / "bad.joblib").write_text("not a pickle")
    bad = yaml.safe_load(spec.read_text())
    bad["files"] = {"model.joblib": "bad.joblib"}
    spec.write_text(yaml.safe_dump(bad))
    with pytest.raises(BundleError, match="joblib"):
        wrap(spec, tmp_path / "b2")
    bad["files"] = {"model.joblib": "missing.joblib"}
    spec.write_text(yaml.safe_dump(bad))
    with pytest.raises(BundleError, match="does not exist"):
        wrap(spec, tmp_path / "b3")


def test_wrap_numpy_and_unknown_component(tmp_path):
    np.save(tmp_path / "w.npy", np.zeros(3, np.float32))
    spec = tmp_path / "s.yaml"
    spec.write_text(yaml.safe_dump({"module": "anomaly", "component": "aggression", "name": "n", "files": {"w.npy": "w.npy"}}))
    out, warns = wrap(spec, tmp_path / "b")
    assert load_manifest(tmp_path / "b")["framework"] == "numpy" and warns
    spec.write_text(yaml.safe_dump({"module": "anomaly", "component": "teleport", "name": "n", "files": {"w.npy": "w.npy"}}))
    with pytest.raises(BundleError, match="unknown"):
        wrap(spec, tmp_path / "c")


def test_wrap_converts_torchscript_to_onnx(tmp_path):
    torch = pytest.importorskip("torch")
    ort = pytest.importorskip("onnxruntime")
    net = torch.nn.Sequential(torch.nn.Conv2d(3, 8, 3, stride=2), torch.nn.AdaptiveAvgPool2d(1), torch.nn.Flatten(), torch.nn.Linear(8, 16)).eval()
    torch.jit.script(net).save(str(tmp_path / "reid.pt"))
    spec = tmp_path / "s.yaml"
    spec.write_text(yaml.safe_dump({
        "module": "reid", "component": "appearance", "name": "ts",
        "files": {"reid.pt": "reid.pt"},
        "convert": {"from": "torchscript"},
        "io": {"input": "images", "output": "embeddings", "embedding_dim": 16},
        "preprocess": {"input_size": [64, 32], "mean": [0.5] * 3, "std": [0.5] * 3, "color": "RGB"},
        "calibration": {"tau_accept": 0.7, "tau_reject": 0.5, "margin_ambiguous": 0.03},
    }))
    out, warns = wrap(spec, tmp_path / "b")
    assert warns == []
    m = load_manifest(tmp_path / "b")
    assert m["framework"] == "onnx" and list(m["files"]) == ["model.onnx"]
    x = np.random.default_rng(0).normal(size=(3, 3, 64, 32)).astype(np.float32)
    got = ort.InferenceSession(str(tmp_path / "b" / "model.onnx"), providers=["CPUExecutionProvider"]).run(None, {"images": x})[0]
    with torch.no_grad():
        ref = net(torch.from_numpy(x)).numpy()
    assert np.abs(got - ref).max() < 1e-4


def test_wrap_state_dict_needs_builder(tmp_path):
    torch = pytest.importorskip("torch")
    torch.save(torch.nn.Linear(4, 2).state_dict(), tmp_path / "sd.pt")
    spec = tmp_path / "s.yaml"
    spec.write_text(yaml.safe_dump({
        "module": "anomaly", "component": "fall", "name": "sd", "files": {"sd.pt": "sd.pt"},
        "convert": {"from": "state_dict", "input_shape": [4]},
    }))
    with pytest.raises(BundleError, match="builder"):
        wrap(spec, tmp_path / "b")


@pytest.fixture()
def site(tmp_path):
    p = tmp_path / "site.yaml"
    p.write_text(yaml.safe_dump({"site": "test", "store": {
        "url": f"sqlite:///{tmp_path / 'db.sqlite'}", "evidence_dir": str(tmp_path / "ev"),
        "eventlog_path": str(tmp_path / "log.jsonl"), "artifacts_dir": str(tmp_path / "artifacts"),
    }}))
    return p


def test_cli_validate_import_list_promote(tmp_path, site, monkeypatch):
    spec = _sklearn_spec(tmp_path)
    r = runner.invoke(bundle_app, ["wrap", str(spec), "--out", str(tmp_path / "b")])
    assert r.exit_code == 0, r.output
    zip_path = tmp_path / "b.zip"
    r = runner.invoke(bundle_app, ["validate", str(zip_path)])
    assert r.exit_code == 0 and "valid: anomaly/fall" in r.output
    # Tamper with a file: validation must fail.
    (tmp_path / "b" / "model.joblib").write_bytes(b"tampered")
    r = runner.invoke(bundle_app, ["validate", str(tmp_path / "b")])
    assert r.exit_code == 1

    # The gate is someone else's module; when it is absent, --promote refuses and leaves the bundle staged.
    monkeypatch.setitem(sys.modules, "parallax.pipelines.evaluation.gate", None)
    r = runner.invoke(bundle_app, ["import", str(zip_path), "--promote", "--site", str(site)])
    assert r.exit_code == 2 and "refusing to promote" in r.output
    reg = Registry(tmp_path / "artifacts")
    version = next(iter(reg.list()["anomaly/fall"]["versions"]))
    assert reg.list()["anomaly/fall"]["production"] is None

    r = runner.invoke(bundle_app, ["list", "--site", str(site)])
    assert r.exit_code == 0 and "anomaly/fall" in r.output and "staged" in r.output

    r = runner.invoke(bundle_app, ["promote", "anomaly", "fall", version, "--site", str(site)])
    assert r.exit_code == 2
    r = runner.invoke(bundle_app, ["promote", "anomaly", "fall", version, "--force", "--note", "demo", "--site", str(site)])
    assert r.exit_code == 0, r.output
    assert reg.list()["anomaly/fall"]["production"] == version
    from parallax.core.eventlog import EventLog

    log = EventLog(tmp_path / "log.jsonl")
    rec = log.records(kind="bundle_promoted")[0]
    assert rec["actor"] == "operator" and rec["payload"]["forced"] is True
    assert log.verify()["ok"]


def test_cli_import_promote_calls_the_gate_when_present(tmp_path, site, monkeypatch):
    calls = []
    fake = types.ModuleType("parallax.pipelines.evaluation.gate")
    fake.run_gate = lambda ctx, module, component, version: calls.append((module, component, version)) or {"passed": True}
    monkeypatch.setitem(sys.modules, "parallax.pipelines.evaluation.gate", fake)
    out, _ = wrap(_sklearn_spec(tmp_path), tmp_path / "b")
    r = runner.invoke(bundle_app, ["import", str(out), "--promote", "--site", str(site)])
    assert r.exit_code == 0, r.output
    assert calls and calls[0][:2] == ("anomaly", "fall") and '"passed": true' in r.output
    fake.run_gate = lambda ctx, module, component, version: {"status": "no_evidence", "promoted": False, "reasons": []}
    r = runner.invoke(bundle_app, ["import", str(out), "--promote", "--site", str(site)])
    assert r.exit_code == 3 and "not promoted" in r.output


def test_cli_train_run_local_records_run(tmp_path, site):
    pytest.importorskip("torch")
    r = runner.invoke(train_app, [
        "run", "--config", str(REPO / "configs/training/reid_smoke.yaml"), "--smoke",
        "--set", f"output_dir={tmp_path / 'run'}", "--set", "epochs=1", "--site", str(site),
    ])
    assert r.exit_code == 0, r.output
    from parallax.core.context import Context

    ctx = Context.load(site)
    runs = ctx.store.query("training_run")
    assert len(runs) == 1 and runs[0]["module"] == "reid" and runs[0]["imported"]["key"] == "reid/appearance"
    kinds = [rec["kind"] for rec in ctx.log.records()]
    assert "training_run" in kinds and "bundle_imported" in kinds
    assert ctx.registry.resolve("reid", "appearance", "latest") is not None


def test_cli_train_kaggle_push_dry_run(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    r = runner.invoke(train_app, ["kaggle-push", "--slug", "tamkeensara/parallax-reid-train", "--config", str(REPO / "configs/training/reid_clip.yaml"), "--dry-run"])
    assert r.exit_code == 0, r.output
    assert (tmp_path / "runs/kaggle/tamkeensara__parallax-reid-train/push/kernel-metadata.json").exists()


def test_cli_kaggle_errors_are_clean(monkeypatch):
    from parallax.pipelines.training import kaggle as kg

    monkeypatch.setattr(kg.shutil, "which", lambda name: None)
    monkeypatch.setattr(kg.importlib.util, "find_spec", lambda name: None)
    r = runner.invoke(train_app, ["kaggle-status", "--slug", "tamkeensara/parallax-reid-train"])
    assert r.exit_code == 1 and "pip install kaggle" in r.output
