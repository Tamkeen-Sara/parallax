"""Measure how well search can tell a woman from a man on the annotated campus clips.

The ground truth of the clips has no sex label, so the people of the labelled calibration
tracklets (``work/gt_calib/tracklets.pkl``, from ``scripts/campus/gt_calibrate.py``) were labelled
female or male by eye from one crop each, on the lab machine; people too small or unclear to tell
were left out. The labels stay in the work area (``work/sexlabel/labels.json``, ground truth id to
"female" or "male") and are never committed.

Two signals are measured:

1. The "Female" output of the ``search/attributes`` bundle, per tracklet (the mean over its first
   five crops, as search stores it) and per person (the mean over the person's tracklets). The
   report gives the area under the ROC curve, the accuracy at the bundle's threshold, and for
   several margins around it the share of tracklets decided and how many of those are wrong.
2. The local vision model asked "man or woman" on each person's largest crop, with the head
   hidden the way search hides it and without hiding it.

These numbers come from four 30 second clips and labels made by eye. They guide the choice of the
search rule and are not an evaluation result.

    python scripts/campus/search_sex_eval.py --site configs/sites/campus_gpu.yaml
"""

from __future__ import annotations

import argparse
import json
import pickle
import shutil
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))


def auc(pos: list[float], neg: list[float]) -> float:
    """Probability that a random positive scores above a random negative (ties count half)."""
    p, n = np.asarray(pos)[:, None], np.asarray(neg)[None, :]
    return float(((p > n).sum() + 0.5 * (p == n).sum()) / max(1, p.size * n.size))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--site", default="configs/sites/campus_gpu.yaml")
    ap.add_argument("--work", default="work/gt_calib")
    ap.add_argument("--labels", default="work/sexlabel/labels.json")
    ap.add_argument("--out", default="work/sexlabel/report.json")
    ap.add_argument("--no-vlm", action="store_true")
    args = ap.parse_args()

    from parallax.core.config import load_settings
    from parallax.core.context import Context
    from parallax.modules.search.attributes import OnnxAttributes
    from parallax.modules.search.image_query import mask_query_crop
    from parallax.modules.search.sex import SexCheck

    settings = load_settings(args.site)
    labels: dict[str, str] = json.loads((ROOT / args.labels).read_text())
    with open(ROOT / args.work / "tracklets.pkl", "rb") as fh:
        tracklets = [t for t in pickle.load(fh) if t.record.gt_identity in labels and t.crops]

    tmp = ROOT / args.work / "sex_store"
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    settings.store.url = f"sqlite:///{tmp.as_posix()}/p.db"
    settings.store.evidence_dir = str(tmp / "evidence")
    settings.store.eventlog_path = str(tmp / "log.jsonl")
    settings.allow_standins = sorted({*settings.allow_standins, "store:sqlite"})
    ctx = Context.from_settings(settings)
    attrs = OnnxAttributes(ctx.bundle_dir("search", "attributes"))
    thr = attrs.threshold("Female")

    per_t = [(t.record.gt_identity, attrs.predict(t.crops[:5])["Female"]) for t in tracklets]
    by_person: dict[str, list[float]] = defaultdict(list)
    for g, p in per_t:
        by_person[g].append(p)
    per_p = [(g, float(np.mean(v))) for g, v in by_person.items()]

    def summary(rows: list[tuple[str, float]]) -> dict:
        pos = [p for g, p in rows if labels[g] == "female"]
        neg = [p for g, p in rows if labels[g] == "male"]
        out = {"n": len(rows), "female": len(pos), "male": len(neg), "auc": round(auc(pos, neg), 4),
               "accuracy_at_threshold": round(float(np.mean([(p >= thr) == (labels[g] == "female") for g, p in rows])), 4),
               "female_recall_at_threshold": round(float(np.mean([p >= thr for p in pos])), 4) if pos else None,
               "male_recall_at_threshold": round(float(np.mean([p < thr for p in neg])), 4) if neg else None, "margins": []}
        for m in (0.0, 0.1, 0.2, 0.3):
            decided = [(g, p) for g, p in rows if p >= thr + m or p < thr - m]
            wrong = [1 for g, p in decided if (p >= thr) != (labels[g] == "female")]
            # As a search gate: "a woman" drops a row below thr - m, "a man" drops one at or above thr + m.
            women_dropped = sum(1 for p in pos if p < thr - m)
            men_dropped = sum(1 for p in neg if p >= thr + m)
            men_kept_for_woman = sum(1 for p in neg if p >= thr - m)
            women_kept_for_man = sum(1 for p in pos if p < thr + m)
            out["margins"].append({"margin": m, "decided": round(len(decided) / max(1, len(rows)), 4), "wrong_of_decided": round(len(wrong) / max(1, len(decided)), 4),
                                   "woman_query_drops_women": women_dropped, "woman_query_keeps_men": men_kept_for_woman,
                                   "man_query_drops_men": men_dropped, "man_query_keeps_women": women_kept_for_man})
        return out

    report = {"protocol": "four annotated 30 s clips (D001, D002, D004, D006), site campus_gpu, sex labelled by eye; not an evaluation result",
              "attribute_model": attrs.name, "threshold": thr, "per_tracklet": summary(per_t), "per_person": summary(per_p)}

    if not args.no_vlm and settings.agent.vlm_base_url:
        check = SexCheck(settings.agent.vlm_base_url, settings.agent.vlm_model, settings.data_class, tuple(settings.agent.lab_hosts))
        best: dict[str, np.ndarray] = {}
        for t in tracklets:
            for c in t.crops:
                g = t.record.gt_identity
                if g not in best or c.shape[0] * c.shape[1] > best[g].shape[0] * best[g].shape[1]:
                    best[g] = c
        for name, prep in (("head_hidden", mask_query_crop), ("head_visible", lambda c: c)):
            answers = {g: check.ask(prep(c)) for g, c in best.items()}
            told = {g: a for g, a in answers.items() if a != "unsure"}
            right = sum(1 for g, a in told.items() if (a == "female") == (labels[g] == "female"))
            report[f"vlm_{name}"] = {"people": len(answers), "answered": len(told), "correct_of_answered": round(right / max(1, len(told)), 4),
                                     "women_called_men": sum(1 for g, a in told.items() if labels[g] == "female" and a == "male"),
                                     "men_called_women": sum(1 for g, a in told.items() if labels[g] == "male" and a == "female")}
    (ROOT / args.out).write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))
    ctx.store.engine.dispose()


if __name__ == "__main__":
    main()
