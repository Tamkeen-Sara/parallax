"""Config loading, dataset readers, retrieval metrics and calibration (no torch needed)."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from parallax.pipelines.training.config import TrainConfig, load_config, load_config_text, parse_override
from parallax.pipelines.training.reid.calibrate import calibrate, eer_threshold, far_frr, threshold_at_far, threshold_at_frr
from parallax.pipelines.training.reid.datasets import discover_root, listing_fingerprint, read_folder, read_market1501
from parallax.pipelines.training.reid.metrics import rank_metrics
from parallax.pipelines.training.synthetic import make_synthetic_folder, make_synthetic_market

REPO = Path(__file__).resolve().parents[1]


def test_both_shipped_configs_load():
    smoke = load_config(REPO / "configs/training/reid_smoke.yaml")
    clip = load_config(REPO / "configs/training/reid_clip.yaml")
    assert smoke.backbone == "tiny-test" and smoke.smoke
    assert clip.backbone == "clip-vit-b16" and clip.input_size == [256, 128] and clip.P * clip.K == 64
    assert clip.kaggle.dataset_sources and clip.kaggle.enable_gpu


def test_config_hash_ignores_location_but_not_training_settings():
    base = load_config(REPO / "configs/training/reid_clip.yaml")
    moved = load_config(REPO / "configs/training/reid_clip.yaml", {"output_dir": "/elsewhere", "notebook": "x", "kaggle.slug": "a/bcd"})
    changed = load_config(REPO / "configs/training/reid_clip.yaml", {"lr": 1e-5})
    assert base.config_hash == moved.config_hash
    assert base.config_hash != changed.config_hash
    assert len(base.config_hash) == 16


def test_overrides_and_validation():
    assert parse_override("calibration.target_rate=0.02") == ("calibration.target_rate", 0.02)
    cfg = load_config_text("module: reid\nepochs: 3\n", {"calibration.target_rate": 0.05})
    assert cfg.epochs == 3 and cfg.calibration.target_rate == 0.05
    with pytest.raises(ValueError):
        TrainConfig(P=1)
    with pytest.raises(ValueError):
        TrainConfig(input_size=[256])
    listed = load_config(REPO / "configs/training/reid_clip.yaml", {"datasets.0.root": "data/market1501"})
    assert listed.datasets[0].root == "data/market1501"
    smoke = TrainConfig(smoke=True, epochs=50)
    assert smoke.effective_epochs() == 10 and smoke.effective_steps_per_epoch(500) == 10


def test_market_reader_drops_junk_and_keeps_distractors(tmp_path):
    root = make_synthetic_market(tmp_path / "m", n_train_ids=4, n_test_ids=3, n_cams=2, images_per_cam=2, junk_images=2)
    (root / "bounding_box_test" / "0000_c1s1_000001_00.jpg").write_bytes((root / "query").iterdir().__next__().read_bytes())
    sp = read_market1501(root)
    assert len({s.pid for s in sp.train}) == 4
    assert all(s.pid != -1 for s in sp.gallery)
    assert any(s.pid == 0 for s in sp.gallery)
    assert len(sp.query) == 3 * 2
    fp = listing_fingerprint(sp.train)
    assert fp["files"] == 4 * 2 * 2 and len(fp["listing_sha256"]) == 16


def test_folder_reader_and_discovery(tmp_path):
    root = make_synthetic_folder(tmp_path / "chirla", n_ids=5, images_per_id=4)
    sp = read_folder(root, train_fraction=0.6)
    assert len({s.pid for s in sp.train}) == 3
    assert len(sp.query) == 2 and len(sp.gallery) == 2 * 3
    assert all(s.camid in (1, 2) for s in sp.train)
    nested = tmp_path / "input" / "some-slug" / "Market-1501-v15.09.15"
    make_synthetic_market(nested, n_train_ids=2, n_test_ids=2, n_cams=2, images_per_cam=1)
    found = discover_root("market1501", "/does/not/exist", "market1501", search_dirs=[tmp_path / "input"])
    assert found == nested


def test_rank_metrics_known_answer():
    # Two identities, two cameras. Query 0 (pid 1, cam 1) has its true match ranked second.
    qf = np.array([[1.0, 0.0]])
    gf = np.array([[0.9, 0.1], [0.8, 0.6], [1.0, 0.0]])
    g_pids, g_cams = [2, 1, 1], [2, 2, 1]
    m = rank_metrics(qf, gf, [1], g_pids, [1], g_cams, ranks=(1, 5))
    # The same-camera copy (index 2) is excluded, so ranking is [pid 2, pid 1].
    assert m["rank1"] == 0.0 and m["rank5"] == 1.0
    assert m["mAP"] == pytest.approx(0.5)


def test_threshold_helpers():
    gen = np.array([0.6, 0.7, 0.8, 0.9])
    imp = np.array([0.1, 0.2, 0.3, 0.65])
    t, eer = eer_threshold(gen, imp)
    far, frr = far_frr(gen, imp, t)
    assert abs(far - frr) <= 0.25 and eer == pytest.approx((far + frr) / 2)
    assert far_frr(gen, imp, threshold_at_far(imp, 0.0))[0] == 0.0
    assert far_frr(gen, imp, threshold_at_frr(gen, 0.0))[1] == 0.0
    sep_t, sep_eer = eer_threshold(np.array([0.8, 0.9]), np.array([0.1, 0.2]))
    assert sep_eer == 0.0 and 0.2 < sep_t < 0.8


def test_calibrate_on_clustered_embeddings():
    rng = np.random.default_rng(0)
    centres = rng.normal(size=(10, 32))
    pids = np.repeat(np.arange(10), 6)
    cams = np.tile([1, 1, 2, 2, 3, 3], 10)
    feats = centres[pids] + 0.6 * rng.normal(size=(60, 32))
    cal = calibrate(feats, pids, cams)
    assert cal["tau_reject"] <= cal["tau_accept"]
    assert cal["margin_ambiguous"] >= 0
    assert cal["genuine_pairs_cross_camera"] is True
    assert cal["genuine_pairs"] == 10 * (15 - 3)
    assert cal["impostor_pairs"] == 60 * 59 // 2 - 10 * 15
    far_rule = calibrate(feats, pids, cams, reject_rule="far")
    assert far_rule["tau_reject"] <= far_rule["tau_accept"]


def test_package_imports_without_torch():
    code = (
        "import sys; sys.modules['torch'] = None\n"
        "import parallax.pipelines.training as t\n"
        "import parallax.pipelines.training.kaggle, parallax.pipelines.training.wrap, parallax.pipelines.training.notebook\n"
        "import parallax.pipelines.training.reid.calibrate, parallax.pipelines.training.reid.metrics, parallax.pipelines.training.reid.datasets\n"
        "import parallax.pipelines.training.synthetic\n"
        "import parallax.cli.train_cmd, parallax.cli.bundle_cmd\n"
        "print('ok')\n"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=REPO)
    assert out.returncode == 0, out.stderr
    assert out.stdout.strip() == "ok"
