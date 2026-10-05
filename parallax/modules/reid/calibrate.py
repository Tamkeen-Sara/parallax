"""Site calibration of Module 2's operating thresholds from labelled tracklets.

Thresholds must be chosen on data the system will not be tested on. The intended protocol is to
calibrate on the gold seed set of the calibration split (for the demo, day 1 only) and then
report identity metrics on the rest.

Scores are computed exactly as the live decision computes them, by ``Gallery.score``, treating
the earlier tracklet of each pair as a one-outfit identity. Then:

- ``tau_accept`` is the higher of the equal error rate threshold and the 99th percentile of
  impostor scores, so a confident match keeps the false accept rate near 1 percent.
- ``tau_reject`` is the 2nd percentile of genuine scores, capped below ``tau_accept``: anything
  under it is very unlikely to be a returning person and becomes a new provisional identity.
- ``margin_ambiguous`` is the 10th percentile of the gap between the genuine score and the best
  impostor score for the same probe, kept between 0.02 and 0.08. It is applied only when the
  runner-up candidate is itself above ``tau_accept``.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Optional

import numpy as np

from parallax.modules.base import TrackletData
from parallax.modules.reid.gallery import Gallery, Identity, Outfit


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


def calibrate(gallery: Gallery, tracklets: list[TrackletData]) -> dict[str, Any]:
    ps = pair_scores(gallery, tracklets)
    g, i = ps["genuine"], ps["impostor"]
    if len(g) < 5 or len(i) < 5:
        raise ValueError(f"not enough labelled pairs to calibrate (genuine {len(g)}, impostor {len(i)})")
    eer_th, eer = eer_threshold(g, i)
    tau_accept = float(max(eer_th, np.percentile(i, 99)))
    tau_reject = float(min(np.percentile(g, 2), tau_accept - 0.01))
    margin = float(min(0.08, max(0.02, np.percentile(ps["margins"], 10)))) if len(ps["margins"]) else 0.03
    return {
        "tau_accept": round(tau_accept, 4),
        "tau_reject": round(tau_reject, 4),
        "margin_ambiguous": round(margin, 4),
        "camera_norm_lambda": gallery.lam,
        "eer": round(eer, 4),
        "far_at_accept": round(float(np.mean(i >= tau_accept)), 4),
        "frr_at_accept": round(float(np.mean(g < tau_accept)), 4),
        "pairs": {"genuine": int(len(g)), "impostor": int(len(i))},
        "genuine_mean": round(float(g.mean()), 4),
        "impostor_mean": round(float(i.mean()), 4),
    }


def save(cal: dict[str, Any], path: str | Path) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(cal, indent=2))
    return p
