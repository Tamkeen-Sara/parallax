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
