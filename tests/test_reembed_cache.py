"""Re-embedding a perception cache keeps detections and changes only the appearance vectors."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest
import yaml

from parallax.core.config import load_settings
from parallax.perception.cache import PerceptionCache, build_cache

ROOT = Path(__file__).resolve().parents[1]


def load_script():
    spec = importlib.util.spec_from_file_location("reembed_cache", ROOT / "scripts/module2/reembed_cache.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class FakeEmbedder:
    name = "fake-clean-bundle"

    def embed(self, crops):
        return np.tile(np.arange(8, dtype=np.float32), (len(crops), 1))


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    vids = ROOT / "data/demo/videos"
    if not (vids / "index.json").exists():
        from parallax.demo.synthetic import generate

        generate(vids)
    video = sorted(vids.glob("*20260901*.mp4"))[0]
    tmp = tmp_path_factory.mktemp("reembed")
    site = tmp / "site.yaml"
    site.write_text(yaml.safe_dump({
        "site": "reembed-test", "strict_models": False, "data_class": "public",
        "cameras": [{"camera_id": "cam01", "name": "cam01", "site": "demo", "source": str(video)}],
        "perception": {"detector": "sidecar", "pose": "sidecar", "sample_fps": 0.2, "min_person_height": 40},
    }), encoding="utf-8")
    settings = load_settings(site)
    src = build_cache(settings, tmp / "cache.pkl", log_every=0)
    return settings, src, tmp


def test_reembedding_replaces_vectors_and_keeps_everything_else(built):
    settings, src, tmp = built
    mod = load_script()
    out = mod.reembed_cache(settings, src, tmp / "clean.pkl", FakeEmbedder(), version="clean-1", log_every=0)
    before, after = PerceptionCache(src), PerceptionCache(out)
    assert after.meta["embedder"] == "fake-clean-bundle" and after.meta["appearance"] == "clean-1"
    assert after.meta["reembedded_frames"] == before.meta["frames"]
    for fb, fa in zip((f for s in before.sessions for f in s), (f for s in after.sessions for f in s)):
        assert fb["persons"] == fa["persons"] and fb["ts"] == fa["ts"]
        if fb["persons"]:
            assert fa["embs"].shape == (len(fa["persons"]), 8)
