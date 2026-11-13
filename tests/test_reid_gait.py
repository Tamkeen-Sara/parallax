"""Gait channel: the bundle loader with a tiny fake ONNX model, the keypoint shift check and the
routing weights fitted at calibration. No real SkeletonGait weights are used here."""

from __future__ import annotations

import numpy as np
import pytest

from parallax.core.bundle import Registry, export_bundle
from parallax.core.config import ReIDConfig
from parallax.core.schemas import Tracklet
from parallax.modules.base import TrackletData
from parallax.modules.reid import calibrate
from parallax.modules.reid.gait import HeuristicGait, OnnxGait, build_gait
from parallax.modules.reid.gallery import Gallery
from parallax.modules.reid.keypoint_shift import keypoint_features, reference_stats, shift_report

onnx = pytest.importorskip("onnx")
pytest.importorskip("onnxruntime")


def walker(rng, frames=40, leg=0.30, noise=0.5, conf=0.9):
    """A COCO-17 keypoint sequence of a person walking in place, hip centred near (300, 200)."""
    base = np.array([[0, -100], [-3, -103], [3, -103], [-6, -100], [6, -100], [-20, -60], [20, -60], [-24, -30], [24, -30],
                     [-25, 0], [25, 0], [-12, 0], [12, 0], [-12, 50], [12, 50], [-12, 100], [12, 100]], np.float32)
    base[13:, 1] = base[11:13, 1].repeat(2)[: 4] + np.array([leg, leg, 2 * leg, 2 * leg]) * 170
    seq = np.zeros((frames, 17, 3), np.float32)
    for t in range(frames):
        k = base.copy()
        s = np.sin(2 * np.pi * t / 14)
        k[[13, 15], 0] += 18 * s
        k[[14, 16], 0] -= 18 * s
        seq[t, :, :2] = k + [300 + 3 * t, 260] + rng.normal(0, noise, k.shape)
        seq[t, :, 2] = conf
    return seq


def tiny_gait_bundle(tmp_path, with_stats=None):
    """A fake model: mean over time of the [1, T, 17, 3] input, flattened to 51 numbers."""
    from onnx import TensorProto, helper

    node1 = helper.make_node("ReduceMean", ["kps"], ["m"], axes=[1], keepdims=0)
    node2 = helper.make_node("Flatten", ["m"], ["emb"], axis=1)
    graph = helper.make_graph(
        [node1, node2], "fake_gait",
        [helper.make_tensor_value_info("kps", TensorProto.FLOAT, [1, None, 17, 3])],
        [helper.make_tensor_value_info("emb", TensorProto.FLOAT, [1, 51])],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    model.ir_version = 8
    path = tmp_path / "fake.onnx"
    onnx.save(model, path)
    files = {"gait.onnx": path}
    if with_stats is not None:
        import json

        (tmp_path / "keypoint_stats.json").write_text(json.dumps(with_stats))
        files["keypoint_stats.json"] = tmp_path / "keypoint_stats.json"
    return export_bundle(tmp_path / "b", "reid", "gait", "fake-gait", files, io={"input": "kps", "embedding_dim": 51, "sequence_length": 20, "keypoint_stats": "keypoint_stats.json"},
                         licence_tag="research", make_zip=False)


def test_promoted_bundle_replaces_the_heuristic_with_no_other_change(tmp_path):
    assert isinstance(build_gait(None), HeuristicGait)
    reg = Registry(tmp_path / "reg")
    m = reg.import_bundle(tiny_gait_bundle(tmp_path))
    reg.promote("reid", "gait", m["version"])
    enc = build_gait(reg.resolve("reid", "gait"))
    assert isinstance(enc, OnnxGait) and enc.name.startswith("onnx:fake-gait")
    rng = np.random.default_rng(0)
    a = enc.encode(list(walker(rng)), 5.0)
    assert a.shape == (51,) and abs(np.linalg.norm(a) - 1.0) < 1e-4
    assert enc.encode(list(walker(rng))[:5], 5.0) is None  # too short to describe a gait


def test_same_walker_scores_higher_than_a_different_build(tmp_path):
    enc = build_gait(tiny_gait_bundle(tmp_path))
    rng = np.random.default_rng(1)
    a1, a2 = (enc.encode(list(walker(rng, leg=0.30)), 5.0) for _ in range(2))
    b = enc.encode(list(walker(rng, leg=0.40)), 5.0)
    assert enc.similarity(a1, a2) > enc.similarity(a1, b)


def test_running_mean_signature_is_compared_by_angle(tmp_path):
    enc = build_gait(tiny_gait_bundle(tmp_path))
    v = np.ones(51, np.float32) / np.sqrt(51)
    assert abs(enc.raw_similarity(v, 0.5 * v) - 1.0) < 1e-5


def test_keypoint_shift_flags_a_different_estimator(tmp_path):
    rng = np.random.default_rng(2)
    train = [walker(rng, leg=0.30, conf=0.9) for _ in range(6)]
    stats = reference_stats(train, "unit-test estimator A")
    enc = build_gait(tiny_gait_bundle(tmp_path, with_stats=stats))
    same = enc.keypoint_shift([walker(rng, leg=0.30, conf=0.9) for _ in range(4)])
    assert same["flagged"] == []
    other = enc.keypoint_shift([walker(rng, leg=0.30, conf=0.5, noise=3.0) for _ in range(4)])
    assert "mean_confidence" in other["flagged"]
    assert keypoint_features(train[0]).shape[1] == len(shift_report(stats, train)["shift"])


def _data(rng, gait_signal, app_signal=0.0, n_people=6, days=2):
    """Tracklets where appearance is informative on day 1 only; gait carries the identity if gait_signal is 1."""
    out = []
    t = 0.0
    for day in range(days):
        for p in range(n_people):
            appearance = np.eye(8)[p] * (1.0 if day == 0 else app_signal) + rng.normal(0, 0.3 if day else 0.05, 8)
            appearance = appearance / np.linalg.norm(appearance)
            gait = np.eye(8)[p] * gait_signal + rng.normal(0, 0.1, 8)
            rec = Tracklet(tracklet_id=f"t{day}{p}", camera_id=f"c{p % 2}", local_track_id=1, start_ts=t, end_ts=t + 5, n_frames=20, gt_identity=f"p{p}")
            out.append(TrackletData(rec, [], appearance.astype(np.float32), gait.astype(np.float32), 1.0, 1.0, [], [], []))
            t += 10
        t += 24 * 3600
    return out


class VectorGait(HeuristicGait):
    """Cosine similarity of raw vectors, so the test controls how informative gait is."""

    def similarity(self, a, b):
        return float((a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-8) + 1) / 2)


def test_routing_weight_comes_from_data_not_from_the_default():
    rng = np.random.default_rng(3)
    informative = calibrate.fit_routing(Gallery(ReIDConfig(), VectorGait(), {"camera_norm_lambda": 0.0}), _data(rng, 1.0), min_pairs=5)
    useless = calibrate.fit_routing(Gallery(ReIDConfig(), VectorGait(), {"camera_norm_lambda": 0.0}), _data(rng, 0.0, app_signal=1.0), min_pairs=5)
    assert informative["gait_weight_max"] > 0.6, informative
    assert useless["gait_weight_max"] <= 0.5 < informative["gait_weight_max"]
    assert informative["routing_source"].startswith("pairs at least")
    assert informative["routing_fit"]["long_gap_pairs"]["auc"]["gait"] > 0.8


def test_gallery_uses_the_fitted_share():
    g = Gallery(ReIDConfig(gait_weight_max=0.7), VectorGait(), {"gait_weight_max": 0.25})
    assert g.gait_weight_max == 0.25


def test_gait_notebook_is_valid_and_follows_the_writing_rules():
    import json
    from pathlib import Path

    path = Path(__file__).resolve().parents[1] / "notebooks" / "kaggle" / "parallax_gait_skeletongait.ipynb"
    text = path.read_text(encoding="utf-8")
    nb = json.loads(text)
    assert nb["nbformat"] == 4
    for c in nb["cells"]:
        if c["cell_type"] == "code":
            compile("".join(c["source"]), "<cell>", "exec")
    assert chr(0x2014) not in text and chr(0x2013) not in text
    assert "research" in text  # the bundle is tagged research, and the notebook says why


def test_a_chunk_that_no_longer_fits_its_identity_scores_below_the_floor():
    """The tracker can jump to a neighbour while a person sits; such a chunk must not keep the first id."""
    import numpy as np

    from parallax.modules.reid.module import inherit_fit

    class Outfit:
        def __init__(self, v):
            self.vec = v

    mine = np.array([1.0, 0.0], np.float32)
    neighbour = np.array([0.6, 0.8], np.float32)
    outfits = [Outfit(mine)]
    assert inherit_fit(outfits, mine) == 1.0
    assert inherit_fit(outfits, neighbour) < 0.7
    assert inherit_fit([], neighbour) == 1.0 and inherit_fit(outfits, None) == 1.0
