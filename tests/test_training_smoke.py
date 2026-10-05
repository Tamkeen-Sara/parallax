"""End-to-end smoke test of Module 2 appearance training on CPU with the tiny-test backbone."""

from __future__ import annotations

import json
import zipfile
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torchvision")
ort = pytest.importorskip("onnxruntime")

from parallax.core.bundle import Registry, load_manifest, validate_bundle  # noqa: E402
from parallax.pipelines.training import load_config, run_training, train  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
SMOKE = REPO / "configs" / "training" / "reid_smoke.yaml"


@pytest.fixture(scope="module")
def smoke_run(tmp_path_factory):
    out = tmp_path_factory.mktemp("smoke")
    result = run_training(SMOKE, {"output_dir": str(out), "keep_intermediate": True})
    return result, out


def test_bundle_is_valid_and_complete(smoke_run):
    result, out = smoke_run
    zpath = Path(result.bundle_path)
    assert zpath == out / "bundle.zip" and zpath.exists()
    assert validate_bundle(result.bundle_dir) == []
    with zipfile.ZipFile(zpath) as zf:
        names = set(zf.namelist())
    assert {"manifest.json", "model.onnx", "eval.json", "calibration.json"} <= names
    m = load_manifest(result.bundle_dir)
    assert (m["module"], m["component"], m["framework"]) == ("reid", "appearance", "onnx")
    assert m["io"] == {"input": "images", "output": "embeddings", "embedding_dim": 512}
    assert m["preprocess"]["input_size"] == [64, 32] and m["preprocess"]["color"] == "RGB"
    assert len(m["preprocess"]["mean"]) == 3 and len(m["preprocess"]["std"]) == 3
    tr = m["training"]
    assert tr["config_hash"] == load_config(SMOKE).config_hash
    assert tr["datasets"][0]["name"] == "synthetic" and tr["datasets"][0]["files"] > 0
    assert "listing_sha256" in tr["datasets"][0]
    assert tr["platform"] in ("local", "kaggle") and tr["hardware"]
    summary = json.loads((out / "summary.json").read_text())
    assert summary["version"] == m["version"]


def test_metrics_are_sane(smoke_run):
    result, _ = smoke_run
    m = result.metrics["synthetic"]
    for k in ("rank1", "rank5", "mAP"):
        assert 0.0 <= m[k] <= 1.0
    assert m["rank1"] <= m["rank5"]
    # Coloured-block identities are easy; anything near chance means the pipeline is broken.
    assert m["rank1"] > 0.5


def test_calibration_keys_and_order(smoke_run):
    result, _ = smoke_run
    cal = json.loads((Path(result.bundle_dir) / "calibration.json").read_text())
    for k in ("tau_accept", "tau_reject", "margin_ambiguous", "camera_norm_lambda", "far_at_accept", "frr_at_accept", "far_at_reject", "frr_at_reject"):
        assert k in cal, k
    assert -1.0 <= cal["tau_reject"] <= cal["tau_accept"] <= 1.0
    assert cal["margin_ambiguous"] >= 0.0
    for k in ("far_at_accept", "frr_at_accept", "far_at_reject", "frr_at_reject"):
        assert 0.0 <= cal[k] <= 1.0
    # Lowering the threshold can only raise FAR and lower FRR.
    assert cal["far_at_reject"] >= cal["far_at_accept"]
    assert cal["frr_at_reject"] <= cal["frr_at_accept"]


def test_onnx_parity_against_reloaded_checkpoint(smoke_run):
    """Rebuild the torch model from the checkpoint and compare it with the ONNX file in the bundle."""
    result, out = smoke_run
    from parallax.pipelines.training.reid.model import build_model

    ck = torch.load(out / "checkpoint.pt", map_location="cpu")
    model = build_model("tiny-test", [64, 32], 512, ck["num_classes"])
    model.load_state_dict(ck["state_dict"])
    model.eval()
    sess = ort.InferenceSession(str(Path(result.bundle_dir) / "model.onnx"), providers=["CPUExecutionProvider"])
    assert sess.get_inputs()[0].name == "images" and sess.get_outputs()[0].name == "embeddings"
    for n in (1, 5):
        x = torch.randn(n, 3, 64, 32)
        with torch.no_grad():
            ref = model(x).numpy()
        got = sess.run(None, {"images": x.numpy()})[0]
        assert got.shape == (n, 512)
        assert float(np.abs(got - ref).max()) < 1e-4
    assert load_manifest(result.bundle_dir)["training"]["onnx_parity"]["max_abs_diff"] < 1e-4


def test_registry_imports_the_zip(smoke_run, tmp_path):
    result, _ = smoke_run
    reg = Registry(tmp_path / "artifacts")
    res = reg.import_bundle(result.bundle_path)
    assert res["key"] == "reid/appearance"
    assert reg.resolve("reid", "appearance", "latest") is not None
    entry = reg.list()["reid/appearance"]["versions"][res["version"]]
    assert entry["status"] == "staged" and "synthetic" in entry["metrics"]


def test_train_returns_path_and_cleans_intermediates(tmp_path):
    path = train(SMOKE, {"output_dir": str(tmp_path), "epochs": 1})
    assert path == tmp_path / "bundle.zip" and path.exists()
    assert not (tmp_path / "reid.onnx").exists()
    assert not (tmp_path / "bundle").exists()
    assert not (tmp_path / "checkpoint.pt").exists()


def test_other_modules_point_to_the_export_cell():
    for module, component in (("anomaly", "fall"), ("search", "text_image")):
        with pytest.raises(NotImplementedError, match="export_cell"):
            run_training({"module": module, "component": component})
