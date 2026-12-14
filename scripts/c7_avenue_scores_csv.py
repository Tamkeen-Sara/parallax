"""Per frame Avenue scores of the C7 open reimplementation, for the anomaly-avenue suite.

The C7 Kaggle kernel (``scripts/kaggle_c7_avenue.py``) saves the object features of the Avenue
training and test videos (velocity histograms, pose keypoints and CLIP appearance vectors). This
script repeats the kernel's scoring on the laptop CPU from those saved features, with no GPU and no
video decoding, and writes ``runs/scores/avenue_frame_scores.csv`` (columns video, frame, score,
label), which the suite reads.

The suite counts these scores as a research comparison, not as gate evidence, because they do not
come from a registered bundle. The micro AUC printed at the end must match the kernel's
``c7_avenue.json``; a difference means the scoring here has drifted from the kernel.

    python scripts/c7_avenue_scores_csv.py
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
log = logging.getLogger("parallax.c7_scores")
FEATS = ("velocity", "pose", "deep")


def nn_dist(q: np.ndarray, qv: np.ndarray, ref: np.ndarray, refv: np.ndarray, exclude_same_clip: bool, chunk: int = 512) -> np.ndarray:
    """Distance from each query row to its nearest reference row, optionally skipping the same clip."""
    import torch

    qt, rt, rv = torch.from_numpy(q).float(), torch.from_numpy(ref).float(), torch.from_numpy(refv)
    out = []
    for s in range(0, len(qt), chunk):
        d = torch.cdist(qt[s:s + chunk], rt)
        if exclude_same_clip:
            d[torch.from_numpy(qv[s:s + chunk])[:, None] == rv[None, :]] = float("inf")
        out.append(d.min(1).values)
    return torch.cat(out).numpy()


def object_scores(tr: dict[str, np.ndarray], te: dict[str, np.ndarray]) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    from sklearn.mixture import GaussianMixture

    s_tr, s_te = {}, {}
    gmm = GaussianMixture(n_components=5, covariance_type="full", random_state=0).fit(tr["vel"])
    s_tr["velocity"], s_te["velocity"] = -gmm.score_samples(tr["vel"]), -gmm.score_samples(te["vel"])
    for key in ("pose", "deep"):
        mtr = ~np.isnan(tr[key]).any(1)
        mte = ~np.isnan(te[key]).any(1)
        a, b = np.full(len(tr[key]), np.nan), np.full(len(te[key]), np.nan)
        a[mtr] = nn_dist(tr[key][mtr], tr["video"][mtr], tr[key][mtr], tr["video"][mtr], True)
        b[mte] = nn_dist(te[key][mte], te["video"][mte], tr[key][mtr], tr["video"][mtr], False)
        s_tr[key], s_te[key] = a, b
        log.info("%s scores ready", key)
    return s_tr, s_te


def frame_scores(s_tr: dict[str, np.ndarray], s_te: dict[str, np.ndarray], te: dict[str, np.ndarray], lengths: list[int],
                 sigma: float = 3.0) -> list[np.ndarray]:
    """Per video frame scores: the sum over features of the largest normalised object score, smoothed."""
    from scipy.ndimage import gaussian_filter1d

    per_video = []
    for vi, n in enumerate(lengths):
        total = np.zeros(n)
        for f in FEATS:
            lo, hi = np.nanmin(s_tr[f]), np.nanmax(s_tr[f])
            z = (s_te[f] - lo) / (hi - lo)
            m = (te["video"] == vi) & ~np.isnan(z) & (te["frame"] < n)
            best = np.full(n, -np.inf)
            np.maximum.at(best, te["frame"][m], z[m])
            best[np.isinf(best)] = 0.0
            total += best
        per_video.append(gaussian_filter1d(total, sigma) if sigma else total)
    return per_video


def main(argv: list[str] | None = None) -> int:
    from scipy.io import loadmat
    from sklearn.metrics import roc_auc_score

    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--features", type=Path, default=ROOT / "runs/kaggle/c7-avenue-attribute-vad/output")
    ap.add_argument("--labels", type=Path, default=ROOT / "data/avenue/ground_truth_demo/testing_label_mask")
    ap.add_argument("--out", type=Path, default=ROOT / "runs/scores/avenue_frame_scores.csv")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    tr = dict(np.load(args.features / "c7_train_features.npz"))
    te = dict(np.load(args.features / "c7_test_features.npz"))
    for d in (tr, te):
        d["pose"] = d["pose"].astype(np.float32)
        d["deep"] = d["deep"].astype(np.float32)
        d["vel"] = d["vel"].astype(np.float64)
    labels = []
    for vi in range(len(te["nframes"])):
        vol = loadmat(str(args.labels / f"{vi + 1}_label.mat"))["volLabel"][0]
        lab = np.array([np.asarray(m).any() for m in vol], dtype=int)
        labels.append(lab[: int(te["nframes"][vi])])
    s_tr, s_te = object_scores(tr, te)
    per_video = frame_scores(s_tr, s_te, te, [len(l) for l in labels])
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["video", "frame", "score", "label"])
        for vi, (s, lab) in enumerate(zip(per_video, labels)):
            for fi, (x, y) in enumerate(zip(s, lab)):
                w.writerow([f"{vi + 1:02d}", fi, f"{x:.6f}", int(y)])
    micro = float(roc_auc_score(np.concatenate(labels), np.concatenate(per_video)))
    kernel = json.loads((args.features / "c7_avenue.json").read_text())["full"]["micro"]
    log.info("written %s frames=%d micro_auc=%.4f kernel_micro_auc=%.4f", args.out, sum(map(len, labels)), micro, kernel)
    return 0 if abs(micro - kernel) < 0.005 else 1


if __name__ == "__main__":
    sys.exit(main())
