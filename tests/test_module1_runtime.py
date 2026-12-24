"""Module 1 Tier 2 runtime: version-tolerant loading, windowed scoring, persistence and the threshold."""

import json
import sys
from types import SimpleNamespace

import numpy as np
import pytest
from sklearn.ensemble import HistGradientBoostingClassifier

from parallax.core.bundle import export_bundle
from parallax.core.config import CascadeConfig
from parallax.core.schemas import Event, EventStatus, Severity
from parallax.modules.anomaly.module import AnomalyModule, FallSpecialist, load_sklearn_model, persisted_max
from parallax.modules.anomaly.recipes import pose_window_v3


def _frame(lying: bool, rng) -> tuple[np.ndarray, list[float]]:
    k = np.zeros((17, 3), np.float32)
    k[:, 2] = 0.9
    if lying:
        k[5:7, :2], k[11:13, :2], k[0, :2] = [200, 400], [300, 405], [150, 398]
        box = [140, 380, 360, 430]
    else:
        k[5:7, :2], k[11:13, :2], k[0, :2] = [250, 200], [252, 300], [250, 160]
        box = [220, 150, 290, 420]
    k[:, :2] += rng.normal(0, 2, (17, 2))
    return k, box


def _stretch(pattern: list[bool], seed: int = 0):
    rng = np.random.default_rng(seed)
    frames = [_frame(lying, rng) for lying in pattern]
    return [f[0] for f in frames], [f[1] for f in frames]


@pytest.fixture(scope="module")
def fall_bundle(tmp_path_factory):
    """A bundle like the notebook's: pose-window-v3 features, 2 s windows, persistence 2."""
    rng = np.random.default_rng(0)
    X, y = [], []
    for i in range(60):
        lying = i % 2 == 0
        kps, boxes = _stretch([lying] * 10, seed=i)
        X.append(pose_window_v3.extract(kps, boxes, 5.0, frame_h=480))
        y.append(int(lying))
    import joblib

    d = tmp_path_factory.mktemp("fall")
    joblib.dump(HistGradientBoostingClassifier(max_iter=30).fit(np.stack(X), y), d / "m.joblib")
    from pathlib import Path

    from parallax.modules.anomaly import recipes

    return export_bundle(
        d / "bundle", "anomaly", "fall", "test-fall", {"model.joblib": d / "m.joblib", "features.py": Path(recipes.__file__).parent / "pose_window_v3.py"},
        framework="sklearn", io={"features": "pose-window-v3", "window_seconds": 2.0}, calibration={"threshold": 0.6, "persistence_windows": 2}, make_zip=False,
    )


def test_persisted_max_matches_the_notebook_rule():
    assert persisted_max([0.1, 0.9, 0.2, 0.8, 0.85], 1) == 0.9
    assert persisted_max([0.1, 0.9, 0.2, 0.8, 0.85], 2) == 0.8
    assert persisted_max([0.7], 2) == 0.7
    assert persisted_max([], 2) == 0.0


def test_bundle_settings_are_read(fall_bundle):
    spec = FallSpecialist(fall_bundle)
    assert (spec.threshold, spec.persistence, spec.window_seconds, spec.window_stride_seconds) == (0.6, 2, 2.0, 0.5)
    rule = FallSpecialist(None)
    assert (rule.window_seconds, rule.persistence) == (0.0, 1)


def test_score_track_uses_windows_and_persistence(fall_bundle):
    spec = FallSpecialist(fall_bundle)
    p_up, info = spec.score_track(*_stretch([False] * 20), 5.0, 480)
    assert info["windows"] > 1 and p_up < spec.threshold
    p_fall, info = spec.score_track(*_stretch([False] * 8 + [True] * 12), 5.0, 480)
    assert p_fall >= spec.threshold and info["persistence_windows"] == 2
    assert info["torso_angle_deg"] > 60 and info["aspect"] > 1.0


def test_rule_specialist_scores_the_whole_stretch_as_before():
    rule = FallSpecialist(None)
    kps, boxes = _stretch([False] * 6 + [True] * 6)
    assert rule.score_track(kps, boxes, 5.0)[0] == rule.probability(kps, boxes, 5.0)[0]


def test_old_loss_module_name_is_aliased(tmp_path, monkeypatch):
    # A minimal pickle that names the Cython loss class under the top-level module "_loss",
    # as scikit-learn 1.6 pickles do.
    from sklearn._loss._loss import CyHalfBinomialLoss

    monkeypatch.delitem(sys.modules, "_loss", raising=False)
    p = tmp_path / "old.pkl"
    p.write_bytes(b"\x80\x02c_loss\nCyHalfBinomialLoss\n)\x81.")
    assert isinstance(load_sklearn_model(p), CyHalfBinomialLoss)


def _module(spec: FallSpecialist, fps: float = 5.0) -> AnomalyModule:
    m = AnomalyModule()
    m.cfg = CascadeConfig()
    m.fps = fps
    m.fall = spec
    m.hist = {}
    m.frame_h = {"cam": 480}
    m.events = {}
    m.counters = {"tier1": 0, "tier2": 0, "confirmed": 0, "closed_normal": 0, "escalated": 0}
    m.ctx = SimpleNamespace(store=None)
    from parallax.modules.anomaly.classroom import CrowdWatch

    m.crowd = CrowdWatch(m.cfg, fps)
    m.phone_flagged, m.crops, m.pending, m.timetable, m.vlm = {}, {}, {}, None, None
    from collections import defaultdict

    m.phone_places, m.phone_scans, m.phone_next, m.phone_recheck = defaultdict(list), {}, {}, {}
    return m


def _fall_event(m: AnomalyModule, pattern: list[bool]) -> Event:
    kps, boxes = _stretch(pattern)
    m.hist[("cam", 1)] = [(i / m.fps, b, k) for i, (k, b) in enumerate(zip(kps, boxes))]
    ts = 8 / m.fps
    return Event(event_id="ev-test", kind="fall", camera_id="cam", ts_start=ts, ts_end=ts, frame_idx=8, score=0.6, severity=Severity.high, tier=1, source_module="anomaly", payload={"local_track_id": 1})


def test_second_look_confirms_a_fall_and_honours_the_threshold(fall_bundle):
    spec = FallSpecialist(fall_bundle)
    m = _module(spec)
    ev = m.second_look(_fall_event(m, [False] * 8 + [True] * 12), now=4.0)
    t2 = ev.payload["tier2"]
    assert t2["specialist"] == "bundle:test-fall@" + json.loads((fall_bundle / "manifest.json").read_text())["version"]
    assert t2["windows"] > 1 and t2["above_threshold"]
    assert ev.status == EventStatus.confirmed and ev.severity == Severity.critical

    # A calibrated threshold above the score keeps the cascade from confirming.
    spec.threshold = min(1.0, ev.score + 0.01)
    ev = m.second_look(_fall_event(m, [False] * 8 + [True] * 12), now=4.0)
    assert ev.status == EventStatus.escalated and not ev.payload["tier2"]["above_threshold"]


def _body(angle_deg: float, hide_hips: bool = False, wide_box: bool = False) -> tuple[np.ndarray, list[float]]:
    """A 200 px tall person pivoting about the feet at (300, 450) by angle_deg from vertical."""
    a = np.radians(angle_deg)
    k = np.zeros((17, 3), np.float32)
    k[:, 2] = 0.9
    for idx, frac in ((0, 0.95), (5, 0.82), (6, 0.82), (11, 0.52), (12, 0.52), (15, 0.0), (16, 0.0)):
        k[idx, :2] = [300 + 200 * frac * np.sin(a), 450 - 200 * frac * np.cos(a)]
    if hide_hips:
        k[11:13, 2] = 0.05
    xs, ys = k[[0, 5, 6, 11, 12, 15, 16], 0], k[[0, 5, 6, 11, 12, 15, 16], 1]
    box = [float(xs.min() - 20), float(ys.min() - 10), float(xs.max() + 20), float(ys.max() + 5)]
    if wide_box:
        box = [box[0] - 90, box[1], box[2] + 90, box[3]]
    return k, box


def _tier1(frames: list[tuple[np.ndarray, list[float]]], fps: float = 5.0) -> list:
    from collections import defaultdict, deque

    from parallax.core.schemas import BBox, Observation
    from parallax.modules.base import FrameContext

    m = _module(FallSpecialist(None), fps)
    m.hist = defaultdict(lambda: deque(maxlen=int(fps * 6)))
    m.flagged_tracks, m.tier2_due = {}, []
    m.tracklet_resolver = lambda cam, tid: None
    flags = []
    for i, (k, b) in enumerate(frames):
        o = Observation(camera_id="cam", frame_idx=i, ts=i / fps, local_track_id=1, bbox=BBox(x1=b[0], y1=b[1], x2=b[2], y2=b[3]), score=0.9, keypoints=k.tolist())
        flags += [e for e in m.on_frame(FrameContext("cam", i, i / fps, np.empty((480, 1, 1), np.uint8), [o], [])) if e.kind == "fall"]
    return flags


def test_tier1_flags_a_fast_fall_from_upright():
    frames = [_body(0)] * 10 + [_body(a) for a in (30, 60, 85)] + [_body(88)] * 5
    flags = _tier1(frames)
    assert len(flags) == 1 and flags[0].payload["hip_drop"] >= 0.25


def test_tier1_ignores_seated_people_and_slow_lying_down():
    # Seated at a desk: a wide box around an upright torso, for a long time.
    assert _tier1([_body(5, wide_box=True)] * 40) == []
    # Walking up and sitting down behind a desk: the hips disappear and the box widens.
    assert _tier1([_body(0)] * 10 + [_body(10, hide_hips=True, wide_box=True)] * 20) == []
    # Lying down slowly over about six seconds: never a fast drop from upright.
    assert _tier1([_body(0)] * 5 + [_body(a) for a in np.linspace(0, 88, 30)] + [_body(88)] * 5) == []
