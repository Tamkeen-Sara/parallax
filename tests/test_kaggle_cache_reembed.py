"""The Kaggle cache notebook has a re-embed mode that keeps detections and only recomputes appearance vectors."""

from __future__ import annotations

import ast
import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def script():
    spec = importlib.util.spec_from_file_location("kaggle_perception_cache", ROOT / "scripts/kaggle_perception_cache.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def source(nb) -> str:
    return "\n".join("".join(c["source"]) for c in nb["cells"])


def test_reembed_notebook_is_valid_python_and_does_not_run_perception(script):
    nb = script.notebook("site: x\n", "x.pkl", "owner/train-kernel", [], reembed=True)
    for c in nb["cells"]:
        ast.parse("".join(c["source"]))
    src = source(nb)
    assert "reembed_cache.py" in src and "build_cache(settings" not in src
    assert "campus_cache_old.pkl" in src and "--cpu" in src and "onnxruntime==1.22.1" in src and "opencv-python-headless" in src


def test_the_default_notebook_still_builds_the_cache(script):
    src = source(script.notebook("site: x\n", "x.pkl", "owner/train-kernel", []))
    assert "build_cache(settings" in src and "reembed_cache.py" not in src


def test_reembed_refuses_a_campus_site(script, tmp_path):
    site = tmp_path / "site.yaml"
    site.write_text("site: s\ndata_class: campus\ncameras: []\n", encoding="utf-8")
    cache = tmp_path / "c.pkl"
    cache.write_bytes(b"x")
    with pytest.raises(SystemExit, match="data_class: public"):
        script.main(["--site", str(site), "--reembed-cache", str(cache), "--no-wait"])


def test_the_notebook_keeps_bytetrack(script):
    """supervision 0.31 dropped ByteTrack; the notebook pins it after every extra install and stops if it is missing."""
    src = source(script.notebook("site: x\n", "x.pkl", "", ["rfdetr"]))
    assert src.count('pip(SUPERVISION') == 2 and 'supervision>=0.20,<0.31' in src
    assert 'hasattr(sv, "ByteTrack")' in src


def test_the_notebook_loads_cudnn_and_stops_without_the_gpu(script):
    src = source(script.notebook("site_id: x\n", "x.pkl", "owner/train", []))
    assert "ort.preload_dlls()" in src and 'assert "CUDAExecutionProvider" in used' in src
    assert 'site["site"] = site.pop("site_id")' in src


def test_a_site_splits_into_one_run_per_day(script, tmp_path, monkeypatch):
    import yaml

    site = tmp_path / "s.yaml"
    site.write_text(yaml.safe_dump({"site_id": "meva_a", "data_class": "public", "perception": {"detector": "rfdetr"}, "cameras": [
        {"camera_id": "G1", "name": "G1", "source": "data/meva_a/proxy/a.r13.mp4", "start_time": "2018-03-07T11:00:00"},
        {"camera_id": "G1", "name": "G1", "source": "data/meva_a/proxy/b.r13.mp4", "start_time": "2018-03-11T11:00:00"}]}), encoding="utf-8")
    out = tmp_path / "run"
    assert script.main(["--site", str(site), "--day", "2018-03-11", "--out-dir", str(out), "--footage", "", "--no-wait"]) == 0
    nb = next(out.glob("*.ipynb"))
    assert nb.name == "perception-cache-meva-a-2018-03-11.ipynb"
    src = nb.read_text()
    assert "b.r13.mp4" in src and "a.r13.mp4" not in src and "meva_a_2018-03-11_cache.pkl" in src
    with pytest.raises(SystemExit, match="no recordings"):
        script.main(["--site", str(site), "--day", "2018-03-09", "--out-dir", str(out), "--footage", "", "--no-wait"])
