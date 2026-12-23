"""Site calibration of Module 2's operating thresholds from labelled tracklets.

Thresholds must be chosen on data the system will not be tested on. The intended protocol is to
calibrate on the gold seed set of the calibration split (for the demo, day 1 only) and then
report identity metrics on the rest.

Scores are computed exactly as the live decision computes them, by ``Gallery.score``, treating
the earlier tracklet of each pair as a one-outfit identity. Then:

- ``tau_accept`` and ``tau_reject`` are chosen by replaying the gallery's decisions over the
  calibration tracklets for a grid of thresholds (``simulate``) and keeping the pair with the most
  correctly identified seconds, where a wrong id costs ``reid.calibration_wrong_cost`` (default
  4, the best of 2, 4 and 8 on the CHIRLA site) times a missing one. Judging isolated pairs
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


WRONG_ID_COST = 4.0


def _as_identity(t: TrackletData, app: Optional[np.ndarray]) -> Identity:
    r = t.record
    ident = Identity(gid=r.tracklet_id, created_ts=r.start_ts)
    if app is not None:
        ident.outfits.append(Outfit(app, 1, r.start_ts, r.end_ts))
    if t.gait is not None:
        ident.gait, ident.gait_count = t.gait.copy(), 1
    # The face too, so pairwise scores include the face channel when its weight is above zero,
    # as the live score does.
    face = getattr(t, "face", None)
    if face is not None:
        ident.face, ident.face_count = face.copy(), 1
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


def _auc(genuine: np.ndarray, impostor: np.ndarray) -> float:
    """Probability that a genuine pair outscores an impostor pair (ties count half)."""
    if len(genuine) == 0 or len(impostor) == 0:
        return float("nan")
    g, i = genuine[:, None], impostor[None, :]
    return float((g > i).mean() + 0.5 * (g == i).mean())


def _logistic_weights(x: np.ndarray, y: np.ndarray, l2: float = 1.0, iters: int = 50) -> np.ndarray:
    """Logistic regression by Newton steps. Returns ``[bias, w_appearance, w_gait]``."""
    a = np.concatenate([np.ones((len(x), 1)), x], axis=1)
    w = np.zeros(a.shape[1])
    reg = l2 * np.eye(a.shape[1])
    reg[0, 0] = 0.0
    for _ in range(iters):
        p = 1.0 / (1.0 + np.exp(-np.clip(a @ w, -30, 30)))
        grad = a.T @ (p - y) + reg @ w
        hess = (a * (p * (1 - p))[:, None]).T @ a + reg + 1e-6 * np.eye(a.shape[1])
        step = np.linalg.solve(hess, grad)
        w -= step
        if np.abs(step).max() < 1e-6:
            break
    return w


def fit_routing(gallery: Gallery, tracklets: list[TrackletData], long_gap_hours: float = 6.0, min_pairs: int = 20) -> Optional[dict[str, Any]]:
    """Derive the largest share of the decision that gait may take from labelled pairs.

    Every earlier and later tracklet pair that has both an appearance vector and a gait signature
    contributes its two scores. A logistic regression on the two scores learns how much each one
    is worth for telling the same person from a different person, and the gait share is
    ``w_gait / (w_appearance + w_gait)``, kept between 0.1 and 0.9. Pairs more than
    ``long_gap_hours`` apart are the ones where clothes may have changed, so when there are
    enough of them the share is fitted on those alone; otherwise on all pairs. The decay of
    appearance with time (``routing_half_life_hours``) needs several days of labelled data to
    estimate and stays a configuration value; the report says which source set the share.
    """
    items = [(t, gallery.normalise(t.appearance, t.record.camera_id, update=False)) for t in tracklets
             if t.record.gt_identity and t.appearance is not None and t.gait is not None]
    items.sort(key=lambda x: x[0].record.start_ts)
    rows = []
    for i, (probe, app) in enumerate(items):
        for gal, gapp in items[:i]:
            if gal.record.end_ts > probe.record.start_ts or len(gal.gait) != len(probe.gait):
                continue
            gap_h = (probe.record.start_ts - gal.record.end_ts) / 3600.0
            rows.append((float(app @ gapp), gallery.gait.similarity(probe.gait, gal.gait), gap_h, float(gal.record.gt_identity == probe.record.gt_identity)))
    if not rows:
        return None
    r = np.array(rows)

    def fit(mask: np.ndarray) -> Optional[dict[str, Any]]:
        y = r[mask, 3]
        if (y == 1).sum() < min_pairs or (y == 0).sum() < min_pairs:
            return None
        w = _logistic_weights(r[mask][:, :2], y)
        pos = np.maximum(w[1:], 0.0)
        share = float(pos[1] / pos.sum()) if pos.sum() > 1e-9 else 0.0
        fused = r[mask][:, :2] @ w[1:]
        return {
            "pairs": {"genuine": int((y == 1).sum()), "impostor": int((y == 0).sum())},
            "weights": {"appearance": round(float(w[1]), 3), "gait": round(float(w[2]), 3)},
            "gait_share": round(share, 4),
            "auc": {
                "appearance": round(_auc(r[mask & (r[:, 3] == 1)][:, 0], r[mask & (r[:, 3] == 0)][:, 0]), 4),
                "gait": round(_auc(r[mask & (r[:, 3] == 1)][:, 1], r[mask & (r[:, 3] == 0)][:, 1]), 4),
                "fused": round(_auc(fused[y == 1], fused[y == 0]), 4),
            },
        }

    allp, longp = fit(np.ones(len(r), bool)), fit(r[:, 2] >= long_gap_hours)
    chosen, source = (longp, f"pairs at least {long_gap_hours:g} h apart") if longp else (allp, "all pairs")
    if chosen is None:
        return None
    return {
        "gait_weight_max": round(float(min(0.9, max(0.1, chosen["gait_share"]))), 4),
        "routing_source": source,
        "routing_fit": {"all_pairs": allp, "long_gap_pairs": longp},
    }


def simulate(gallery: Gallery, tracklets: list[TrackletData], cal: dict[str, float], window_s: float = 4.0, wrong_cost: float = WRONG_ID_COST,
             detail: bool = False):
    """Replay the gallery's decisions over the calibration tracklets with the given thresholds.

    Tracklets are assigned in closing order, in batches as the live module batches them, and every
    decision enters the gallery before later ones are made, so a threshold is judged by its effect
    on the growing gallery and not only on isolated pairs. Each identity is mapped one to one to
    the labelled person it covers longest. Returns (value, correct share, wrong share) over the
    labelled seconds, where value is correct minus ``wrong_cost`` times wrong.

    The wrong share mixes two different errors: a second id for a person (a split, the id is
    owned by nobody) and an id that also covers another person (a wrong merge). With ``detail``
    a fourth item gives them apart, ``{"split": share, "wrong_merge": share}``; a face veto can
    only ever prevent the second kind.
    """
    from parallax.modules.reid.gallery import _day

    g = Gallery(gallery.cfg, gallery.gait, cal)
    g.cam_mean, g.cam_n = gallery.cam_mean, gallery.cam_n
    g.gait_weight_max = gallery.gait_weight_max
    g.face_weight_max = gallery.face_weight_max
    g.face_veto = bool(cal.get("face_veto", gallery.face_veto))
    g.face_veto_min = float(cal.get("face_veto_min", gallery.face_veto_min))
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
    out = ((correct - wrong_cost * wrong) / total, correct / total, wrong / total)
    if detail:
        split = sum(s for (gid, gt), s in overlap.items() if gid not in owner)
        merge = sum(s for (gid, gt), s in overlap.items() if gid in owner and owner[gid] != gt)
        return out + ({"split": split / total, "wrong_merge": merge / total},)
    return out


def _tune_by_replay(gallery: Gallery, tracklets: list[TrackletData], ps: dict[str, Any]) -> tuple[float, float, float, float, float]:
    """Accept and reject thresholds with the best replayed decisions on the calibration data."""
    g, i = ps["genuine"], ps["impostor"]
    lo, hi = float(np.percentile(g, 5)), float(max(np.percentile(i, 99.9), np.percentile(g, 60)))
    grid = np.linspace(lo, hi, 16)
    margin = float(min(0.08, max(0.02, np.percentile(ps["margins"], 10)))) if len(ps["margins"]) else 0.03
    cost = float(getattr(gallery.cfg, "calibration_wrong_cost", WRONG_ID_COST))
    best = None
    for gap in (0.02, 0.1, 0.2, 0.35):
        row = []
        for tau in grid:
            cal = {"tau_accept": float(tau), "tau_reject": float(tau - gap), "margin_ambiguous": margin, "camera_norm_lambda": gallery.lam}
            row.append((simulate(gallery, tracklets, cal, wrong_cost=cost), float(tau)))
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
    routing = fit_routing(gallery, tracklets) if gallery.gait.kind != "none" else None
    if routing:
        gallery.gait_weight_max = routing["gait_weight_max"]
    # Per-camera normalisation helps weak embedders and can hurt a trained one, so the site keeps
    # whichever setting gives better replayed decisions on the calibration data. When the labelled
    # tracklets carry faces, the face channel's weight is chosen the same way, from a small grid
    # that includes 0 (channel off), so faces are used only where they improve the decisions.
    with_face = sum(1 for t in tracklets if t.record.gt_identity and getattr(t, "face", None) is not None)
    face_grid = sorted({0.0, 0.5, 1.0, 2.0}) if with_face >= 5 else [gallery.face_weight_max]
    trials = []
    for fw in face_grid:
        gallery.face_weight_max = fw
        for lam in sorted({gallery.lam, 0.0}, reverse=True):
            gallery.lam = lam
            ps = pair_scores(gallery, tracklets)
            if len(ps["genuine"]) < 5 or len(ps["impostor"]) < 5:
                raise ValueError(f"not enough labelled pairs to calibrate (genuine {len(ps['genuine'])}, impostor {len(ps['impostor'])})")
            trials.append((_tune_by_replay(gallery, tracklets, ps), lam, ps, fw))
    # Ties go to the larger normalisation and then to the smaller face weight, the more cautious choice.
    (value, tau_accept, tau_reject, correct, wrong), gallery.lam, ps, gallery.face_weight_max = max(trials, key=lambda x: (x[0][0], x[1], -x[3]))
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
        "face_weight_max": gallery.face_weight_max,
        "face_tracklets": int(with_face),
        # The best replay value for each face weight and normalisation tried, so a site can see how
        # much the face channel changed the decisions and not only the weight that won.
        "face_weight_trials": [{"face_weight_max": fw, "camera_norm_lambda": lam, "value": round(float(r[0]), 4),
                                "correct": round(float(r[3]), 4), "wrong": round(float(r[4]), 4)} for r, lam, _, fw in trials],
        "eer": round(eer, 4),
        "replay_correct": round(correct, 4),
        "replay_wrong": round(wrong, 4),
        "far_at_accept": round(float(np.mean(i >= tau_accept)), 4),
        "frr_at_accept": round(float(np.mean(g < tau_accept)), 4),
        "pairs": {"genuine": int(len(g)), "impostor": int(len(i))},
        "genuine_mean": round(float(g.mean()), 4),
        "impostor_mean": round(float(i.mean()), 4),
        **(gait_cal or {}),
        **(routing or {}),
    }


def save(cal: dict[str, Any], path: str | Path) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(cal, indent=2))
    return p
