"""The Module 1 v3 notebook's fall model goes through the export cell into the live Tier 2 runtime."""

import json
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

from parallax.core.bundle import load_manifest, validate_bundle
from parallax.modules.anomaly.module import FallSpecialist
from parallax.modules.anomaly.recipes import pose_window_v3

NB_DIR = Path(__file__).resolve().parents[1] / "notebooks" / "kaggle"


def _person(T: int, lying: bool, rng) -> tuple[list[np.ndarray], list[list[float]]]:
    kps, boxes = [], []
    for t in range(T):
        k = np.zeros((17, 3), np.float32)
        k[:, 2] = 0.9
        if lying:
            k[5:7, :2], k[11:13, :2], k[0, :2] = [200, 400], [300, 405], [150, 398]
            boxes.append([140, 380, 360, 430])
        else:
            k[5:7, :2], k[11:13, :2], k[0, :2] = [250, 200], [252, 300], [250, 160]
            boxes.append([220, 150, 290, 420])
        k[:, :2] += rng.normal(0, 2, (17, 2))
        kps.append(k)
    return kps, boxes


def test_v3_names_are_found_and_the_recipe_travels_with_the_bundle(tmp_path):
    rng = np.random.default_rng(0)
    X, y = [], []
    for i in range(40):
        lying = i % 2 == 0
        kps, boxes = _person(10, lying, rng)
        X.append(pose_window_v3.extract(kps, boxes, 5.0, frame_h=480))
        y.append(int(lying))
    clf = HistGradientBoostingClassifier(max_iter=20).fit(np.stack(X), y)
    ns = {
        "__name__": "__main__",
        "EXPORT_DIR": str(tmp_path),
        "FALL_CLF": "the v2 model, which must not be picked",
        "FALL_CLF_DEPLOY": clf,
        "FALL_THR_DEPLOY": 0.6,
        "FALL_THR": 0.9,
        "CFG": {"persist": 3, "fall_span_sec": 2.5},
        "RESULTS": {"fall_deploy": {"cv_video_f1": 0.91}},
    }
    exec(compile((NB_DIR / "export_cell_module1.py").read_text(), "export_cell_module1.py", "exec"), ns)

    d = tmp_path / "bundle_anomaly_fall"
    assert validate_bundle(d) == []
    m = load_manifest(d)
    assert "features.py" in m["files"] and m["io"]["features"] == "pose-window-v3"
    assert m["io"]["window_seconds"] == 2.5
    cal = json.loads((d / "calibration.json").read_text())
    assert cal == {"threshold": 0.6, "persistence_windows": 3}

    spec = FallSpecialist(d)
    assert spec.threshold == 0.6
    lying, upright = _person(10, True, rng), _person(10, False, rng)
    p_lying, _ = spec.probability(*lying, 5.0, 480)
    p_upright, _ = spec.probability(*upright, 5.0, 480)
    assert p_lying > 0.5 > p_upright
