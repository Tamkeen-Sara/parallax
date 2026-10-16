"""Compare fall bundles on the same RTMPose window features, the way the platform would serve them.

The Kaggle run of ``parallax_m1_fall.ipynb`` saves ``m1_fall_features.npz``: the 33 window
features of every Le2i and UR Fall video, computed from rtmlib RTMPose keypoints at about five
poses per second (the live sample rate). Every bundle given here is scored on exactly those
windows with its own threshold and persistence rule:

* Le2i Home rooms, window level: AUC, and recall, precision and false positive rate at the
  bundle's threshold on single windows.
* Le2i Home rooms, video level: each video's score is the highest score that
  ``persistence_windows`` consecutive windows reach, compared with the threshold.
* UR Fall, sequence level, scored the same way. A bundle trained with UR Fall sequences (the
  notebook's deployment model) has seen these sequences, so its UR Fall row is in-sample and
  only the notebook's cross-validated UR Fall numbers are fair for it.

The Home rooms are held out from every model compared here, so that block is the fair comparison.

Usage, from the repository root::

    python scripts/module1/compare_fall_bundles.py FEATURES.npz BUNDLE_DIR [BUNDLE_DIR ...] [--out runs/module1/compare_fall.json]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

from parallax.modules.anomaly.module import load_sklearn_model, persisted_max


def _auc(y, s) -> float:
    y = np.asarray(y)
    return float(roc_auc_score(y, s)) if 0 < y.sum() < len(y) else float("nan")


def _report(y, s, thr: float) -> dict:
    y, s = np.asarray(y), np.asarray(s)
    hit = s >= thr
    return {
        "auc": _auc(y, s),
        "n_pos": int(y.sum()),
        "n_neg": int((y == 0).sum()),
        "recall": float(hit[y == 1].mean()) if (y == 1).any() else float("nan"),
        "precision": float(y[hit].mean()) if hit.any() else float("nan"),
        "false_alarm_rate": float(hit[y == 0].mean()) if (y == 0).any() else float("nan"),
    }


def _grouped(keys: np.ndarray, order: np.ndarray, p: np.ndarray, labels: np.ndarray, k: int) -> tuple[list[int], list[float]]:
    ys, ss = [], []
    for key in dict.fromkeys(keys.tolist()):
        m = np.where(keys == key)[0]
        m = m[np.argsort(order[m], kind="stable")]
        ys.append(int(labels[m].max()))
        ss.append(persisted_max(p[m], k))
    return ys, ss


def evaluate(features: Path, bundle_dir: Path) -> dict:
    d = np.load(features, allow_pickle=False)
    manifest = json.loads((bundle_dir / "manifest.json").read_text())
    cal = json.loads((bundle_dir / "calibration.json").read_text())
    thr, k = float(cal["threshold"]), int(cal.get("persistence_windows", 1))
    model = load_sklearn_model(bundle_dir / next(f for f in manifest["files"] if f.endswith((".joblib", ".pkl"))))

    home = ~np.isin(d["le2i_scene"], ["Coffee_room_01", "Coffee_room_02"])
    p_home = model.predict_proba(d["le2i_X"][home])[:, 1]
    vy, vs = _grouped(d["le2i_video"][home], d["le2i_start"][home], p_home, d["le2i_video_label"][home], k)
    p_ur = model.predict_proba(d["ur_X"])[:, 1]
    uy, us = _grouped(d["ur_seq"], np.arange(len(p_ur)), p_ur, d["ur_label"], k)
    return {
        "bundle": f"{manifest['name']}@{manifest['version']}",
        "threshold": thr,
        "persistence_windows": k,
        "home_rooms_window": _report(d["le2i_y"][home], p_home, thr),
        "home_rooms_video": _report(vy, vs, thr),
        "ur_fall_sequence": _report(uy, us, thr),
    }


def _fmt(r: dict) -> str:
    return f"AUC {r['auc']:.3f}  recall {r['recall']:.3f}  precision {r['precision']:.3f}  false alarms {r['false_alarm_rate']:.3f}  (pos {r['n_pos']}, neg {r['n_neg']})"


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("features", type=Path)
    ap.add_argument("bundles", type=Path, nargs="+")
    ap.add_argument("--out", type=Path, default=Path("runs/module1/compare_fall.json"))
    a = ap.parse_args()
    results = [evaluate(a.features, b) for b in a.bundles]
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(results, indent=2))
    for r in results:
        print(f"{r['bundle']}  (threshold {r['threshold']:.3f}, persistence {r['persistence_windows']})")
        for key in ("home_rooms_window", "home_rooms_video", "ur_fall_sequence"):
            print(f"  {key:18s} {_fmt(r[key])}")
    print(f"written to {a.out}")
