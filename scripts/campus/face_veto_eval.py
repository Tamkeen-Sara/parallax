"""Measure the face veto of Module 2 on the labelled campus calibration tracklets.

``scripts/campus/gt_calibrate.py`` keeps the labelled tracklets of the annotated clips (D001,
D002, D004 and D006) in ``work/gt_calib/tracklets.pkl``. This script replays the gallery's
decisions over them, with the calibrated thresholds and the face weight at 0, once without and
with the face veto at each of several face cosine levels, and reports the share of labelled seconds
identified correctly and wrongly in each case. With ``--research`` it also replays the threshold
search with the veto on, to see whether the veto moves the best thresholds.

The numbers are within clip identities on those four clips only. They guide a calibration choice
and are not an evaluation result. Nothing is written unless ``--write`` is given, in which case
``face_veto`` is added to the site calibration file.

    python scripts/campus/face_veto_eval.py --site configs/sites/campus_gpu.yaml
"""

from __future__ import annotations

import argparse
import json
import pickle
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))


def face_pairs(labelled: list, levels: list[float]) -> dict:
    """SFace cosine of labelled tracklet pairs that both carry a face, for one person and for two.

    For each veto level: the share of one-person pairs it would wrongly keep apart, and the share
    of two-person pairs it could keep apart. Also the two-person pairs that appearance alone would
    accept (cosine at least 0.83), which are the only ones a veto could ever save.
    """
    import numpy as np

    faced = [t for t in labelled if getattr(t, "face", None) is not None]
    same, diff, diff_close = [], [], []
    for i, a in enumerate(faced):
        for b in faced[:i]:
            f = float(a.face @ b.face)
            if a.record.gt_identity == b.record.gt_identity:
                same.append(f)
            else:
                diff.append(f)
                if float(a.appearance @ b.appearance) >= 0.83:
                    diff_close.append(f)
    same_a, diff_a = np.array(same), np.array(diff)
    if not len(same_a) or not len(diff_a):
        return {}
    return {
        "one_person_pairs": len(same_a), "two_person_pairs": len(diff_a),
        "one_person_p5_p50": np.percentile(same_a, [5, 50]).round(3).tolist(),
        "two_person_p50_p99": np.percentile(diff_a, [50, 99]).round(3).tolist(),
        "levels": {str(lv): {"one_person_blocked": round(float((same_a < lv).mean()), 4), "two_person_blocked": round(float((diff_a < lv).mean()), 4)}
                   for lv in levels},
        "two_person_pairs_appearance_would_accept": len(diff_close),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--site", default="configs/sites/campus_gpu.yaml")
    ap.add_argument("--work", default="work/gt_calib")
    ap.add_argument("--calibration", default="runs/calibration/campus_gpu_gt.json")
    ap.add_argument("--write", action="store_true", help="Add face_veto to the calibration file when it helps")
    ap.add_argument("--levels", type=float, nargs="+", default=[0.363, 0.2, 0.1], help="Face cosine levels below which the veto applies")
    ap.add_argument("--research", action="store_true", help="Also search the thresholds again with the veto on (slow)")
    args = ap.parse_args()

    from parallax.core.config import load_settings
    from parallax.core.context import Context
    from parallax.core.eventlog import EventLog
    from parallax.modules.reid.calibrate import calibrate, simulate
    from parallax.modules.reid.module import ReIDModule

    settings = load_settings(args.site)
    site_log = EventLog(settings.store.eventlog_path)
    work = ROOT / args.work
    with open(work / "tracklets.pkl", "rb") as fh:
        labelled = pickle.load(fh)

    # A throwaway store, only so the module loads the site's appearance and gait encoders.
    tmp = work / "veto_store"
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    settings.store.url = f"sqlite:///{tmp.as_posix()}/p.db"
    settings.store.evidence_dir = str(tmp / "evidence")
    settings.store.eventlog_path = str(tmp / "log.jsonl")
    settings.allow_standins = sorted({*settings.allow_standins, "store:sqlite"})
    settings.reid.site_calibration = None
    ctx = Context.from_settings(settings)
    reid = ReIDModule()
    reid.load(ctx)
    gallery = reid.gallery

    cal_path = ROOT / args.calibration
    cal_doc = json.loads(cal_path.read_text())
    keys = ("tau_accept", "tau_reject", "margin_ambiguous", "camera_norm_lambda", "face_weight_max")
    cal = {k: cal_doc[k] for k in keys}
    gallery.gait_weight_max = float(cal_doc.get("gait_weight_max", gallery.gait_weight_max))
    # The gait score mapping fitted at calibration, as the live module applies it.
    if gallery.gait.calibratable and "gait_centre" in cal_doc and cal_doc.get("gait") == gallery.gait.name:
        gallery.gait.set_calibration(cal_doc["gait_centre"], cal_doc["gait_scale"])
    gallery.face_weight_max = float(cal["face_weight_max"])
    cost = float(settings.reid.calibration_wrong_cost)
    with_face = sum(1 for t in labelled if getattr(t, "face", None) is not None)

    def row(extra: dict) -> dict:
        # The wrong share is given apart as splits and wrong merges: a veto can only prevent merges.
        value, correct, wrong, kinds = simulate(gallery, labelled, {**cal, **extra}, wrong_cost=cost, detail=True)
        return {**extra, "value": round(value, 4), "correct": round(correct, 4), "wrong": round(wrong, 4),
                "split": round(kinds["split"], 4), "wrong_merge": round(kinds["wrong_merge"], 4)}

    no_veto = row({"face_veto": False})
    vetoes = [row({"face_veto": True, "face_veto_min": lvl}) for lvl in args.levels]
    rows: dict = {"no_veto": no_veto, "veto": vetoes}
    if args.research:
        # The threshold search again, with the veto on at the first level.
        gallery.face_veto, gallery.face_veto_min = True, args.levels[0]
        recal = calibrate(gallery, labelled)
        gallery.face_veto = False
        best = {k: recal[k] for k in keys}
        value, correct, wrong = simulate(gallery, labelled, {**best, "face_veto": True, "face_veto_min": args.levels[0]}, wrong_cost=cost)
        rows["veto_recalibrated"] = {"thresholds": best, "value": round(value, 4), "correct": round(correct, 4), "wrong": round(wrong, 4)}

    report = {"protocol": "within clip identities of D001, D002, D004 and D006, site campus_gpu; not an evaluation result",
              "tracklets": len(labelled), "with_face": with_face, "thresholds": cal, "face_pairs": face_pairs(labelled, args.levels), **rows}
    print(json.dumps(report, indent=1, default=str))

    # A veto level is kept only if it lowers wrong identifications without costing correct ones.
    good = [v for v in vetoes if v["wrong"] < no_veto["wrong"] and v["correct"] >= no_veto["correct"] - 0.005]
    best_v = min(good, key=lambda v: (v["wrong"], -v["correct"])) if good else None
    site_log.append("face_veto_measured", "reid", {"site_id": settings.site, "no_veto": no_veto, "veto": vetoes,
                                                   "chosen": best_v, "written": bool(args.write and best_v)})
    if args.write and best_v:
        cal_doc["face_veto"] = True
        cal_doc["face_veto_min"] = best_v["face_veto_min"]
        cal_doc["face_veto_trial"] = {"no_veto": no_veto, "veto": vetoes}
        cal_path.write_text(json.dumps(cal_doc, indent=2))
        print(f"wrote face_veto into {cal_path}")
    ctx.store.engine.dispose()


if __name__ == "__main__":
    main()
