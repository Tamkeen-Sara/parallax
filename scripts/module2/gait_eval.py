"""Cross-camera retrieval with the appearance channel, the gait channel and both fused.

The tracklets come from replaying a perception cache through the real ``ReIDModule`` (so the
gait signature of each tracklet is made exactly as in the live pipeline, with whichever gait
encoder is loaded: the heuristic, or a ``reid/gait`` bundle given with ``--gait``). Then:

* Each tracklet that has both an appearance vector and a gait signature is a query or a gallery
  item, and the gallery for a query holds only tracklets seen on a different camera.
* Queries come from every day after the first. Day 1 is the calibration day: it fits the gait
  score mapping and the fused weights, so no test pair is used to set them.
* Two strata are reported. "same day" galleries hold tracklets from the query's own day (clothes
  are the same). "cross day" galleries hold tracklets from other days (clothes may differ).
* Metrics are rank 1 and mAP over queries that have at least one correct gallery item.

    python scripts/module2/gait_eval.py --cache <cache.pkl> --site configs/sites/campus.yaml --gait runs/bundles/skeletongait_grew.zip --out out.json
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import pickle
import sys
import tempfile
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts" / "module2"))


def _day(ts: float) -> str:
    return (dt.datetime.fromtimestamp(ts, dt.timezone.utc) + dt.timedelta(hours=5)).date().isoformat()


def retrieval(score: np.ndarray, qid: list[str], gid: list[str], allowed: np.ndarray) -> dict:
    r1 = []
    ap = []
    for i in range(len(qid)):
        cols = np.where(allowed[i])[0]
        if len(cols) == 0:
            continue
        match = np.array([gid[j] == qid[i] for j in cols])
        if not match.any():
            continue
        order = np.argsort(-score[i, cols], kind="stable")
        m = match[order]
        r1.append(float(m[0]))
        hits = np.cumsum(m)
        ap.append(float((hits[m] / (np.where(m)[0] + 1)).mean()))
    return {"queries": len(r1), "rank1": round(float(np.mean(r1)), 3) if r1 else None, "mAP": round(float(np.mean(ap)), 3) if ap else None}


def main(argv: list[str] | None = None) -> int:
    import reid_lab as lab
    from parallax.core.config import load_settings
    from parallax.modules.reid import calibrate
    from parallax.modules.reid.gallery import Gallery

    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--cache", required=True)
    ap.add_argument("--site", required=True)
    ap.add_argument("--gait", default=None)
    ap.add_argument("--set", dest="sets", action="append", default=[])
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)

    with open(a.cache, "rb") as fh:
        data = pickle.load(fh)
    meta, sessions = data["meta"], data["sessions"]
    raw = yaml.safe_load(Path(a.site).read_text())
    for s in a.sets:
        k, v = s.split("=", 1)
        lab._set(raw, k, v)
    raw.setdefault("reid", {})["site_calibration"] = None
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
        tmp = Path(td)
        cfg = tmp / "site.yaml"
        cfg.write_text(yaml.safe_dump(raw))
        settings = load_settings(cfg)
        ctx, module = lab._module(settings, tmp / "m", meta["embedder"], {}, a.gait)
        got: list = []
        module.listeners.append(got.append)
        lab._replay(module, sessions)
        gallery = Gallery(settings.reid, module.gait, {"camera_norm_lambda": 0.4})
        items = [t for t in got if t.record.gt_identity and t.appearance is not None and t.gait is not None]
        for t in items:
            gallery.normalise(t.appearance, t.record.camera_id, update=True)
        app = [gallery.normalise(t.appearance, t.record.camera_id, update=False) for t in items]
        days = [_day(t.record.start_ts) for t in items]
        first = min(days)
        cal_items = [t for t, d in zip(items, days) if d == first]
        gait_cal = calibrate.fit_gait(module.gait, cal_items) if module.gait.calibratable else None
        if gait_cal:
            module.gait.set_calibration(gait_cal["gait_centre"], gait_cal["gait_scale"])
        routing = calibrate.fit_routing(gallery, cal_items, min_pairs=10)
        wts = (routing or {}).get("routing_fit", {}).get("all_pairs") or {}
        w = wts.get("weights", {"appearance": 1.0, "gait": 1.0})
        n = len(items)
        s_app = np.array([[float(app[i] @ app[j]) for j in range(n)] for i in range(n)])
        s_gait = np.array([[module.gait.similarity(items[i].gait, items[j].gait) if len(items[i].gait) == len(items[j].gait) else 0.0 for j in range(n)] for i in range(n)])
        s_fused = max(w["appearance"], 0.0) * s_app + max(w["gait"], 0.0) * s_gait
        qid = [str(t.record.gt_identity) for t in items]
        cam = [t.record.camera_id for t in items]
        diff_cam = np.array([[cam[i] != cam[j] for j in range(n)] for i in range(n)])
        same_day = np.array([[days[i] == days[j] for j in range(n)] for i in range(n)])
        is_q = np.array([d != first for d in days])
        out = {"cache": a.cache, "embedder": meta["embedder"], "gait": module.gait.name, "tracklets_with_both": n,
               "calibration_day": first, "gait_calibration": gait_cal, "fused_weights": w, "routing": routing, "strata": {}}
        for name, mask in (("same_day", same_day), ("cross_day", ~same_day)):
            allowed = diff_cam & mask & (np.arange(n)[None, :] >= 0)
            allowed = allowed & is_q[:, None]
            qi = np.where(is_q)[0]
            res = {}
            for ch, sc in (("appearance", s_app), ("gait", s_gait), ("fused", s_fused)):
                res[ch] = retrieval(sc[qi], [qid[i] for i in qi], qid, allowed[qi] | False)
            out["strata"][name] = res
        ctx.store.engine.dispose()
    print(json.dumps(out["strata"]))
    if a.out:
        Path(a.out).write_text(json.dumps(out, indent=1, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
