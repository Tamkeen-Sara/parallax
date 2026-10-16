"""Site calibration of Module 2's operating thresholds from labelled tracklets.

Thresholds must be chosen on data the system will not be tested on. The intended protocol is to
calibrate on the gold seed set of the calibration split (for the demo, day 1 only) and then
report identity metrics on the rest.

Scores are computed exactly as the live decision computes them, by ``Gallery.score``, treating
the earlier tracklet of each pair as a one-outfit identity. Then:

- ``tau_accept`` and ``tau_reject`` are chosen by replaying the gallery's decisions over the
  calibration tracklets for a grid of thresholds (``simulate``) and keeping the pair with the most
  correctly identified seconds, where a wrong id costs twice a missing one. Judging isolated pairs
  at a 1 percent false accept rate set the accept threshold far too high for a growing gallery and
  left most returning people without an id. The per-camera normalisation strength is chosen the
  same way.
- ``margin_ambiguous`` is the 10th percentile of the gap between the genuine score and the best
  impostor score for the same probe, kept between 0.02 and 0.08. It is applied only when the
  runner-up candidate is itself above ``tau_accept``.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Optional

import numpy as np

from parallax.core.schemas import IdentityVerdictKind
from parallax.modules.base import TrackletData
from parallax.modules.reid.gallery import Gallery, Identity, Outfit


WRONG_ID_COST = 2.0


def _as_identity(t: TrackletData, app: Optional[np.ndarray]) -> Identity:
    r = t.record
    ident = Identity(gid=r.tracklet_id, created_ts=r.start_ts)
    if app is not None:
        ident.outfits.append(Outfit(app, 1, r.start_ts, r.end_ts))
    if t.gait is not None:
        ident.gait, ident.gait_count = t.gait.copy(), 1
    ident.intervals.append((r.start_ts, r.end_ts, r.camera_id))
    return ident


def pair_scores(gallery: Gallery, tracklets: list[TrackletData]) -> dict[str, Any]:
    items = [(t, gallery.normalise(t.appearance, t.record.camera_id, update=False) if t.appearance is not None else None) for t in tracklets if t.record.gt_identity]
    items.sort(key=lambda x: x[0].record.start_ts)
    genuine, impostor, margins = [], [], []
    for i, (probe, app) in enumerate(items):
        best_imp = None
        best_gen = None
        for gal, gapp in items[:i]:
            if gal.record.end_ts > probe.record.start_ts:
                continue
            s = gallery.score(probe, app, _as_identity(gal, gapp)).score
            if s < -1:
                continue
            if gal.record.gt_identity == probe.record.gt_identity:
                genuine.append(s)
                best_gen = s if best_gen is None else max(best_gen, s)
            else:
                impostor.append(s)
                best_imp = s if best_imp is None else max(best_imp, s)
        if best_gen is not None and best_imp is not None:
            margins.append(best_gen - best_imp)
    return {"genuine": np.array(genuine), "impostor": np.array(impostor), "margins": np.array(margins)}


def eer_threshold(genuine: np.ndarray, impostor: np.ndarray) -> tuple[float, float]:
    cands = np.unique(np.concatenate([genuine, impostor]))
    best = (1.0, 0.0)
    for th in cands:
        far = float(np.mean(impostor >= th))
        frr = float(np.mean(genuine < th))
        gap = abs(far - frr)
        if gap < best[0]:
            best = (gap, float(th))
    th = best[1]
    return th, float(np.mean(impostor >= th))


def fit_gait(encoder, tracklets: list[TrackletData]) -> Optional[dict[str, Any]]:
    """Fit the gait score mapping of a learned encoder from labelled tracklet pairs.

    The centre is the equal error rate threshold of raw gait similarity; the scale is a quarter
    of the gap between the genuine and impostor means, so the two means land near 0.88 and 0.12
    after the logistic. Returns None when there are too few pairs with gait to fit it.
    """
    items = [t for t in tracklets if t.record.gt_identity and t.gait is not None]
    genuine, impostor = [], []
    for i, a in enumerate(items):
        for b in items[:i]:
            s = encoder.raw_similarity(a.gait, b.gait)
            (genuine if a.record.gt_identity == b.record.gt_identity else impostor).append(s)
    g, imp = np.array(genuine), np.array(impostor)
    if len(g) < 5 or len(imp) < 5:
        return None
    centre, eer = eer_threshold(g, imp)
    scale = max((float(g.mean()) - float(imp.mean())) / 4.0, 1e-3)
    return {
        "gait_centre": round(centre, 5),
        "gait_scale": round(scale, 5),
        "gait_eer": round(eer, 4),
        "gait_pairs": {"genuine": int(len(g)), "impostor": int(len(imp))},
    }


def simulate(gallery: Gallery, tracklets: list[TrackletData], cal: dict[str, float], window_s: float = 4.0, wrong_cost: float = WRONG_ID_COST) -> tuple[float, float, float]:
    """Replay the gallery's decisions over the calibration tracklets with the given thresholds.

    Tracklets are assigned in closing order, in batches as the live module batches them, and every
    decision enters the gallery before later ones are made, so a threshold is judged by its effect
    on the growing gallery and not only on isolated pairs. Each identity is mapped one to one to
    the labelled person it covers longest. Returns (value, correct share, wrong share) over the
    labelled seconds, where value is correct minus ``wrong_cost`` times wrong.
    """
    from parallax.modules.reid.gallery import _day

    g = Gallery(gallery.cfg, gallery.gait, cal)
    g.cam_mean, g.cam_n = gallery.cam_mean, gallery.cam_n
    order = sorted(tracklets, key=lambda t: t.record.end_ts)
    gid_of: dict[str, str] = {}
    k = 0
    while k < len(order):
        end = k
        while end < len(order) and order[end].record.end_ts - order[k].record.end_ts < window_s:
            end += 1
        batch = [(t, g.normalise(t.appearance, t.record.camera_id, update=False) if t.appearance is not None else None) for t in order[k:end]]
        k = end
        for comp in g.components(batch):
            items = [batch[c] for c in comp]
            for (t, app), v in zip(items, g.assign(items)):
                if v.verdict == IdentityVerdictKind.unknown:
                    ident = g.new_identity(t.record.start_ts)
                elif v.verdict == IdentityVerdictKind.known:
                    ident = g.ids[v.global_id]
                else:
                    continue
                g.absorb(ident, t, app, _day(t.record.start_ts), None)
                gid_of[t.record.tracklet_id] = ident.gid
        for keep, gone, _ in g.merge_provisional():
            for tid, gid in gid_of.items():
                if gid == gone:
                    gid_of[tid] = keep
    overlap: dict[tuple[str, str], float] = {}
    total = 0.0
    for t in tracklets:
        r = t.record
        if not r.gt_identity:
            continue
        dur = max(r.end_ts - r.start_ts, 0.2)
        total += dur
        if r.tracklet_id in gid_of:
            key = (gid_of[r.tracklet_id], r.gt_identity)
            overlap[key] = overlap.get(key, 0.0) + dur
    owner: dict[str, str] = {}
    used: set[str] = set()
    for (gid, gt), _ in sorted(overlap.items(), key=lambda kv: -kv[1]):
        if gid not in owner and gt not in used:
            owner[gid] = gt
            used.add(gt)
    correct = sum(s for (gid, gt), s in overlap.items() if owner.get(gid) == gt)
    wrong = sum(s for (gid, gt), s in overlap.items() if owner.get(gid) != gt)
    total = max(total, 1e-6)
    return (correct - wrong_cost * wrong) / total, correct / total, wrong / total


def _tune_by_replay(gallery: Gallery, tracklets: list[TrackletData], ps: dict[str, Any]) -> tuple[float, float, float, float, float]:
    """Accept and reject thresholds with the best replayed decisions on the calibration data."""
    g, i = ps["genuine"], ps["impostor"]
    lo, hi = float(np.percentile(g, 5)), float(max(np.percentile(i, 99.9), np.percentile(g, 60)))
    grid = np.linspace(lo, hi, 16)
    margin = float(min(0.08, max(0.02, np.percentile(ps["margins"], 10)))) if len(ps["margins"]) else 0.03
    best = None
    for gap in (0.02, 0.1, 0.2, 0.35):
        row = []
        for tau in grid:
            cal = {"tau_accept": float(tau), "tau_reject": float(tau - gap), "margin_ambiguous": margin, "camera_norm_lambda": gallery.lam}
            row.append((simulate(gallery, tracklets, cal), float(tau)))
        # Several thresholds often decide identically; take the middle of the first best run.
        vals = np.array([v[0][0] for v in row])
        top = float(vals.max())
        first = int(np.argmax(vals))
        last = first
        while last + 1 < len(row) and vals[last + 1] >= top - 1e-9:
            last += 1
        tau = (row[first][1] + row[last][1]) / 2
        cand = (top, tau, tau - gap, row[first][0][1], row[first][0][2])
        if best is None or cand[0] > best[0]:
            best = cand
    return best


def calibrate(gallery: Gallery, tracklets: list[TrackletData]) -> dict[str, Any]:
    # A learned gait encoder is calibrated first, so the fused scores below already use it.
    gait_cal = fit_gait(gallery.gait, tracklets) if getattr(gallery.gait, "calibratable", False) else None
    if gait_cal:
        gallery.gait.set_calibration(gait_cal["gait_centre"], gait_cal["gait_scale"])
    # Per-camera normalisation helps weak embedders and can hurt a trained one, so the site keeps
    # whichever setting gives better replayed decisions on the calibration data.
    trials = []
    for lam in sorted({gallery.lam, 0.0}, reverse=True):
        gallery.lam = lam
        ps = pair_scores(gallery, tracklets)
        if len(ps["genuine"]) < 5 or len(ps["impostor"]) < 5:
            raise ValueError(f"not enough labelled pairs to calibrate (genuine {len(ps['genuine'])}, impostor {len(ps['impostor'])})")
        trials.append((_tune_by_replay(gallery, tracklets, ps), lam, ps))
    (value, tau_accept, tau_reject, correct, wrong), gallery.lam, ps = max(trials, key=lambda x: (x[0][0], x[1]))
    g, i = ps["genuine"], ps["impostor"]
    eer_th, eer = eer_threshold(g, i)
    # Calibration days rarely contain the hard cases of later days (new clothes), so the accept
    # threshold never drops below the pairwise floor: the equal error point or a 1 percent pairwise
    # false accept rate, whichever is higher.
    floor = float(max(eer_th, np.percentile(i, 99)))
    if floor > tau_accept:
        tau_reject, tau_accept = tau_reject + (floor - tau_accept), floor
    margin = float(min(0.08, max(0.02, np.percentile(ps["margins"], 10)))) if len(ps["margins"]) else 0.03
    return {
        "tau_accept": round(tau_accept, 4),
        "tau_reject": round(tau_reject, 4),
        "margin_ambiguous": round(margin, 4),
        "camera_norm_lambda": gallery.lam,
        "eer": round(eer, 4),
        "replay_correct": round(correct, 4),
        "replay_wrong": round(wrong, 4),
        "far_at_accept": round(float(np.mean(i >= tau_accept)), 4),
        "frr_at_accept": round(float(np.mean(g < tau_accept)), 4),
        "pairs": {"genuine": int(len(g)), "impostor": int(len(i))},
        "genuine_mean": round(float(g.mean()), 4),
        "impostor_mean": round(float(i.mean()), 4),
        **(gait_cal or {}),
    }


def save(cal: dict[str, Any], path: str | Path) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(cal, indent=2))
    return p
