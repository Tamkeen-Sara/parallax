"""Operating thresholds for the Re-ID runtime, fitted on a held-out validation split (NumPy only).

The runtime compares a new tracklet with known identities by cosine similarity and makes one
of three decisions:

* similarity at or above ``tau_accept``: attach to the best identity;
* similarity below ``tau_reject``: open a new identity;
* in between, or when the best and second best identities are closer than
  ``margin_ambiguous``: mark the decision as ambiguous and let a later tier resolve it.

Genuine pairs are pairs of images of the same person seen by different cameras (falling back
to any two images of the same person when no cross-camera pairs exist). Impostor pairs are
images of different people. With FAR(t) the share of impostor pairs scoring at or above t, and
FRR(t) the share of genuine pairs scoring below t:

* ``tau_accept`` is the equal error rate threshold, where FAR equals FRR.
* ``tau_reject`` uses ``reject_rule``. With the default ``frr`` rule it is the threshold below
  which only ``target_rate`` (1 percent) of genuine pairs fall, so opening a new identity
  under it rarely splits a real person. The ``far`` rule instead uses the threshold where FAR
  equals ``target_rate``. That threshold sits above the EER threshold whenever the EER exceeds
  ``target_rate``, which would put the reject line above the accept line, so ``tau_reject`` is
  always clamped to at most ``tau_accept``. The FAR-1-percent threshold is reported as
  ``tau_far_target`` either way.
* ``margin_ambiguous`` is the given percentile (25th by default) of the margin between the
  best and the second best identity, over validation queries whose best identity is correct.
  Identities are compared by their best-matching image, which mirrors how the runtime
  compares a tracklet with an identity's stored views.
"""

from __future__ import annotations

from typing import Optional, Sequence

import numpy as np

from parallax.pipelines.training.reid.metrics import l2_normalize


def _pairs(feats: np.ndarray, pids: np.ndarray, cams: np.ndarray, max_impostor_pairs: int, seed: int) -> tuple[np.ndarray, np.ndarray, bool]:
    n = len(feats)
    rng = np.random.default_rng(seed)
    genuine: list[np.ndarray] = []
    cross_only = True
    order = np.argsort(pids, kind="stable")
    sorted_pids = pids[order]
    bounds = np.flatnonzero(np.diff(sorted_pids)) + 1
    groups = np.split(order, bounds)
    for idx in groups:
        if len(idx) < 2:
            continue
        s = feats[idx] @ feats[idx].T
        iu = np.triu_indices(len(idx), 1)
        cross = cams[idx][iu[0]] != cams[idx][iu[1]]
        genuine.append(np.stack([s[iu], cross.astype(np.float32)], axis=1))
    gen = np.concatenate(genuine) if genuine else np.zeros((0, 2), np.float32)
    if gen.size and gen[:, 1].any():
        gen_scores = gen[gen[:, 1] > 0, 0]
    else:
        cross_only = False
        gen_scores = gen[:, 0] if gen.size else np.zeros(0, np.float32)

    total_pairs = n * (n - 1) // 2
    if total_pairs <= max_impostor_pairs:
        s = feats @ feats.T
        iu = np.triu_indices(n, 1)
        diff = pids[iu[0]] != pids[iu[1]]
        imp_scores = s[iu][diff]
    else:
        i = rng.integers(0, n, size=max_impostor_pairs)
        j = rng.integers(0, n, size=max_impostor_pairs)
        keep = pids[i] != pids[j]
        imp_scores = np.einsum("ij,ij->i", feats[i[keep]], feats[j[keep]])
    return gen_scores.astype(np.float64), imp_scores.astype(np.float64), cross_only


def far_frr(genuine: np.ndarray, impostor: np.ndarray, t: float) -> tuple[float, float]:
    far = float(np.mean(impostor >= t)) if len(impostor) else 0.0
    frr = float(np.mean(genuine < t)) if len(genuine) else 0.0
    return far, frr


def eer_threshold(genuine: np.ndarray, impostor: np.ndarray) -> tuple[float, float]:
    """Return (threshold, equal error rate)."""
    if len(genuine) == 0 or len(impostor) == 0:
        raise ValueError("calibration needs both genuine and impostor pairs")
    g, im = np.sort(genuine), np.sort(impostor)
    if im[-1] < g[0]:
        # Perfectly separated: any threshold in the gap gives zero error; take the midpoint.
        return float((im[-1] + g[0]) / 2), 0.0
    cand = np.unique(np.concatenate([g, im]))
    far = 1.0 - np.searchsorted(im, cand, side="left") / len(im)
    frr = np.searchsorted(g, cand, side="left") / len(g)
    k = int(np.argmin(np.abs(far - frr)))
    return float(cand[k]), float((far[k] + frr[k]) / 2)


def threshold_at_far(impostor: np.ndarray, rate: float) -> float:
    """Smallest threshold whose false accept rate is at most ``rate``."""
    desc = np.sort(impostor)[::-1]
    k = int(np.floor(rate * len(desc)))
    if k >= len(desc):
        return float(desc[-1])
    return float(np.nextafter(desc[k], np.inf))


def threshold_at_frr(genuine: np.ndarray, rate: float) -> float:
    """Largest threshold whose false reject rate is at most ``rate``."""
    asc = np.sort(genuine)
    k = int(np.floor(rate * len(asc)))
    return float(asc[min(k, len(asc) - 1)])


def identity_margins(feats: np.ndarray, pids: np.ndarray, cams: np.ndarray, chunk: int = 512) -> tuple[np.ndarray, float]:
    """Top-1 minus top-2 identity margins for correctly matched queries, and top-1 identity accuracy.

    Each image is a query against all other images, with itself and same-identity images from
    the same camera removed. An identity's score is its best image similarity.
    """
    order = np.argsort(pids, kind="stable")
    f, p, c = feats[order], pids[order], cams[order]
    starts = np.concatenate([[0], np.flatnonzero(np.diff(p)) + 1])
    group_pids = p[starts]
    if len(group_pids) < 2:
        return np.zeros(0), 0.0
    margins: list[float] = []
    correct = total = 0
    for a in range(0, len(f), chunk):
        s = f[a : a + chunk] @ f.T
        for r in range(s.shape[0]):
            i = a + r
            row = s[r].copy()
            row[(p == p[i]) & (c == c[i])] = -np.inf
            row[i] = -np.inf
            per_id = np.maximum.reduceat(row, starts)
            if not np.isfinite(per_id[group_pids == p[i]]).any():
                continue
            total += 1
            top2 = np.argsort(-per_id)[:2]
            if group_pids[top2[0]] == p[i]:
                correct += 1
                second = per_id[top2[1]]
                if np.isfinite(second):
                    margins.append(float(per_id[top2[0]] - second))
    return np.asarray(margins), (correct / total if total else 0.0)


def calibrate(
    feats: np.ndarray,
    pids: Sequence[int],
    cams: Sequence[int],
    reject_rule: str = "frr",
    target_rate: float = 0.01,
    margin_percentile: float = 25.0,
    camera_norm_lambda: Optional[float] = 0.4,
    max_impostor_pairs: int = 2_000_000,
    seed: int = 0,
) -> dict:
    """Fit the thresholds described in the module docstring. Returns the calibration.json content."""
    feats = l2_normalize(feats)
    pids, cams = np.asarray(pids), np.asarray(cams)
    gen, imp, cross_only = _pairs(feats, pids, cams, max_impostor_pairs, seed)
    tau_accept, eer = eer_threshold(gen, imp)
    tau_far = threshold_at_far(imp, target_rate)
    tau_frr = threshold_at_frr(gen, target_rate)
    raw_reject = tau_frr if reject_rule == "frr" else tau_far
    tau_reject = min(raw_reject, tau_accept)
    margins, top1_id_acc = identity_margins(feats, pids, cams)
    margin = float(np.percentile(margins, margin_percentile)) if len(margins) else 0.0
    far_a, frr_a = far_frr(gen, imp, tau_accept)
    far_r, frr_r = far_frr(gen, imp, tau_reject)
    out = {
        "tau_accept": round(tau_accept, 6),
        "tau_reject": round(tau_reject, 6),
        "margin_ambiguous": round(max(margin, 0.0), 6),
        "far_at_accept": far_a,
        "frr_at_accept": frr_a,
        "far_at_reject": far_r,
        "frr_at_reject": frr_r,
        "eer": eer,
        "tau_far_target": round(tau_far, 6),
        "tau_frr_target": round(tau_frr, 6),
        "tau_reject_clamped": bool(raw_reject > tau_accept),
        "reject_rule": reject_rule,
        "target_rate": target_rate,
        "margin_percentile": margin_percentile,
        "top1_identity_accuracy": top1_id_acc,
        "genuine_pairs": int(len(gen)),
        "impostor_pairs": int(len(imp)),
        "genuine_pairs_cross_camera": cross_only,
        "val_images": int(len(feats)),
        "val_identities": int(len(np.unique(pids))),
    }
    if camera_norm_lambda is not None:
        out["camera_norm_lambda"] = camera_norm_lambda
    return out
