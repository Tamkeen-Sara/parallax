"""The Phase A P4 loop on site A: proposals, a reviewed sample, a release, a refit and the measured gain.

The loop audits Module 2 (re-identification) on public MEVA site A with a person in the middle.

``prepare`` samples tracklet pairs from the site store, lets Module 2's appearance decision propose
same, different or cannot tell for each pair, sends every pair to a person and opens a review study
for one annotator. The sample mixes three kinds of pair, because random pairs are almost all
different people and would teach nothing:

* consecutive pieces of one tracker id on one camera, where the tracker may have jumped people;
* pairs on different cameras that Module 2 put under one person id, which is where a wrong
  identity would sit;
* pairs on different cameras spread over the upper part of the appearance similarity range, so the
  refit has examples on both sides of any threshold.

``finish`` freezes the reviewed labels into a label release and then refits Module 2's pairwise
accept and reject thresholds on half of the release and tests them on the other half, and the
other way round (two folds). The before figures use the thresholds that ship with the production
appearance bundle. It also reports how often Module 2's own person ids agree with the reviewer.
The result goes to the store as a ``retraining_loop`` document, which the Pipeline quality page
shows, and to ``results/p4_retraining_loop_meva_a.json``.

What is refitted is a pair of thresholds on the stored tracklet vectors, not the network weights:
150 pairs cannot retrain a network, but they can recalibrate its decision for a new site. The
thresholds refitted on all pairs are applied to the site only when ``--calibration-out`` is given, and the
result always carries the trade-off curve of wrong identities against abstentions behind that choice.
Simulated reviews are refused unless ``--allow-simulated`` is given, and then the result says so.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import random
import sys
import time
from pathlib import Path
from typing import Any, Optional

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

log = logging.getLogger("parallax.p4_loop")
TASK = "identity_pair"
LABELS = ("same", "different")
WRONG_COST = 3.0  # a wrong identity costs three abstentions: a person can resolve an abstention, not a silent error
# The trade-off curve refits the thresholds at each of these costs. A low cost buys fewer abstentions
# with more wrong identities; a high cost the other way round. WRONG_COST is the chosen point.
COST_SWEEP = (0.25, 0.5, 1.0, 1.5, 2.0, 3.0, 5.0, 8.0, 12.0, 20.0)


def decide(sim: float, accept: float, reject: float) -> str:
    """Module 2's pairwise decision: same at or above accept, different at or below reject, else abstain."""
    if sim >= accept:
        return "same"
    if sim <= reject:
        return "different"
    return "cannot_tell"


def wilson(k: int, n: int, z: float = 1.96) -> Optional[list[float]]:
    if n == 0:
        return None
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5) / d
    return [round(max(0.0, c - h), 4), round(min(1.0, c + h), 4)]


def tally(rows: list[tuple[float, str]], accept: float, reject: float) -> dict[str, Any]:
    """Decisions against the reviewer's labels. ``rows`` are (similarity, human label in same or different)."""
    n = len(rows)
    out = {"pairs": n, "correct": 0, "wrong": 0, "abstained": 0, "false_same": 0, "false_different": 0}
    for sim, gold in rows:
        d = decide(sim, accept, reject)
        if d == "cannot_tell":
            out["abstained"] += 1
        elif d == gold:
            out["correct"] += 1
        else:
            out["wrong"] += 1
            out["false_same" if d == "same" else "false_different"] += 1
    diff = sum(1 for _, g in rows if g == "different")
    out["wrong_identity_rate"] = round(out["wrong"] / n, 4) if n else None
    out["wrong_identity_ci95"] = wilson(out["wrong"], n)
    out["false_same_rate_of_different"] = round(out["false_same"] / diff, 4) if diff else None
    out["abstention_rate"] = round(out["abstained"] / n, 4) if n else None
    return out


def fit_thresholds(rows: list[tuple[float, str]], wrong_cost: float = WRONG_COST) -> tuple[float, float]:
    """The accept and reject thresholds that maximise correct minus ``wrong_cost`` times wrong on ``rows``.

    Candidates are the midpoints between neighbouring similarities, plus one value below and one above
    all of them, so the fit can also choose to never accept or never reject. Ties go to the widest
    abstention band, the cautious choice.
    """
    sims = sorted({round(s, 6) for s, _ in rows})
    cands = [sims[0] - 1e-3] + [(a + b) / 2 for a, b in zip(sims, sims[1:])] + [sims[-1] + 1e-3] if sims else [0.0]
    best: Optional[tuple[float, float, float, float]] = None
    for i, rej in enumerate(cands):
        for acc in cands[i:]:
            t = tally(rows, acc, rej)
            value = t["correct"] - wrong_cost * t["wrong"]
            key = (value, acc - rej)
            if best is None or key > (best[0], best[1]):
                best = (value, acc - rej, acc, rej)
    assert best is not None
    return round(best[2], 4), round(best[3], 4)


def held_out(rows: dict[str, tuple[float, str]], wrong_cost: float) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Two folds: thresholds fitted at ``wrong_cost`` on one half and scored on the other, then pooled."""
    folds = []
    for k in (0, 1):
        fit = [v for iid, v in rows.items() if fold_of(iid) == k]
        test = [v for iid, v in rows.items() if fold_of(iid) != k]
        acc, rej = fit_thresholds(fit, wrong_cost)
        folds.append({"fit_on": len(fit), "tested_on": len(test), "refit": {"accept": acc, "reject": rej}, "after": tally(test, acc, rej)})
    n = sum(f["after"]["pairs"] for f in folds)
    w = sum(f["after"]["wrong"] for f in folds)
    ab = sum(f["after"]["abstained"] for f in folds)
    return folds, {"pairs": n, "wrong": w, "abstained": ab, "wrong_identity_rate": round(w / n, 4) if n else None,
                   "wrong_identity_ci95": wilson(w, n), "abstention_rate": round(ab / n, 4) if n else None}


def tradeoff_curve(rows: dict[str, tuple[float, str]], costs: tuple[float, ...] = COST_SWEEP) -> list[dict[str, Any]]:
    """Held out wrong identity rate against abstention rate as the cost of a wrong identity grows.

    Every point is scored on pairs its thresholds were not fitted on, so the curve shows what a
    choice of cost would deliver on new pairs, with the uncertainty of a small sample.
    """
    out = []
    for c in costs:
        folds, pooled = held_out(rows, c)
        out.append({"wrong_cost": c, **pooled, "fold_thresholds": [f["refit"] for f in folds],
                    "thresholds_on_all": dict(zip(("accept", "reject"), fit_thresholds(list(rows.values()), c))),
                    "chosen": c == WRONG_COST})
    return out


def with_tables(result: dict[str, Any]) -> dict[str, Any]:
    """The result with a title, a source and tables, so the Results page can show it."""
    pooled = result["pooled_held_out"]
    ids = result["module2_person_ids"]
    ci = lambda v: f"{v[0]:.3f} to {v[1]:.3f}" if v else ""
    rate_rows = [[name, pooled[k]["pairs"], pooled[k]["wrong"], pooled[k]["wrong_identity_rate"], ci(pooled[k]["wrong_identity_ci95"]),
                  pooled[k]["abstained"], pooled[k]["abstention_rate"]]
                 for k, name in (("before", "Bundle thresholds"), ("after", "Thresholds refitted on the other half"))]
    answers = [[k.replace("_", " "), v] for k, v in sorted(result["reviewed_labels"].items(), key=lambda kv: -kv[1])]
    answers += [["not sure", result.get("not_sure", 0)], ["not answered yet", result["pending"]]]
    return {
        "title": "P4 retraining loop on site A: reviewed identity pairs",
        "module": "annotation",
        "description": "Module 2's same or different decision on reviewed tracklet pairs of site A, before and after refitting its two thresholds on the review.",
        "source": f"scripts/p4_site_a_loop.py finish, study {result['study_id']}, label release {result['release_id']}, {result['measured_at']}",
        **result,
        "tables": [
            {"title": "Held out decisions on the pairs the reviewer called same or different",
             "columns": ["Thresholds", "Pairs", "Wrong", "Wrong identity rate", "95% interval", "Abstained", "Abstention rate"], "rows": rate_rows},
            {"title": "Wrong identities against abstentions as the cost of a wrong identity changes (held out)",
             "columns": ["Cost of a wrong identity", "Pairs", "Wrong identity rate", "95% interval", "Abstention rate",
                         "Accept on all pairs", "Reject on all pairs", "Chosen"],
             "rows": [[p["wrong_cost"], p["pairs"], p["wrong_identity_rate"], ci(p["wrong_identity_ci95"]), p["abstention_rate"],
                       p["thresholds_on_all"]["accept"], p["thresholds_on_all"]["reject"], "yes" if p["chosen"] else ""]
                      for p in result.get("tradeoff_curve", [])],
             "chart": {"x": "Abstention rate", "y": "Wrong identity rate", "interval": "95% interval", "mark": "Chosen"}},
            {"title": "The reviewer's answers", "columns": ["Answer", "Pairs"], "rows": answers},
            {"title": "Module 2 person ids against the reviewer",
             "columns": ["Module 2", "Pairs", "Reviewer disagrees"],
             "rows": [["Same person id", ids["pairs_linked"], ids["linked_but_reviewer_says_different"]],
                      ["Different person ids", ids["pairs_not_linked"], ids["not_linked_but_reviewer_says_same"]]]},
        ],
    }


def write_site_calibration(path: Path, result: dict[str, Any], bundle: Path) -> None:
    """Module 2's site calibration with the refitted thresholds, bound to the bundle they were fitted for."""
    manifest = json.loads((bundle / "manifest.json").read_text())
    cal = {**result["refit_on_all"]}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({
        "tau_accept": cal["accept"], "tau_reject": cal["reject"],
        "embedder": f"onnx:{manifest.get('name')}@{manifest.get('version')}",
        "source": "scripts/p4_site_a_loop.py finish",
        "study_id": result["study_id"], "release_id": result["release_id"], "wrong_cost": result["wrong_cost"],
        "reviewed_pairs": result["pooled_held_out"]["after"]["pairs"],
        "note": "Only the accept and reject thresholds are refitted; the margin, camera normalisation and gait weight come from the bundle.",
    }, indent=1) + "\n")


def fold_of(item_id: str) -> int:
    """A fixed half for each item, from a hash of its id, so the split does not depend on order."""
    return int(hashlib.sha256(item_id.encode()).hexdigest(), 16) % 2


def sample_pairs(docs: list[dict[str, Any]], sim: np.ndarray, rng: random.Random, n_cont: int, n_linked: int,
                 n_by_sim: int, quantiles: tuple[float, ...], overlap_groups: list[list[str]]) -> list[tuple[int, int, str]]:
    """Choose pairs as (index a, index b, stratum). ``sim`` is the full similarity matrix of ``docs``."""
    together = {(a, b) for g in overlap_groups for a in g for b in g}

    def plausible(i: int, j: int) -> bool:
        a, b = docs[i], docs[j]
        if a["camera_id"] == b["camera_id"]:
            return False
        at_once = min(a["end_ts"], b["end_ts"]) > max(a["start_ts"], b["start_ts"])
        # Two cameras that do not see the same place cannot hold one person at the same moment.
        return not at_once or (a["camera_id"], b["camera_id"]) in together

    chosen: list[tuple[int, int, str]] = []
    seen: set[tuple[int, int]] = set()

    def add(i: int, j: int, stratum: str) -> None:
        key = (min(i, j), max(i, j))
        if key not in seen:
            seen.add(key)
            chosen.append((key[0], key[1], stratum))

    by_track: dict[tuple[str, Any], list[int]] = {}
    for i, d in enumerate(docs):
        by_track.setdefault((d["camera_id"], d.get("local_track_id")), []).append(i)
    cont = []
    for idx in by_track.values():
        idx.sort(key=lambda i: docs[i]["start_ts"])
        cont += list(zip(idx, idx[1:]))
    rng.shuffle(cont)
    for i, j in cont[:n_cont]:
        add(i, j, "same_track_continuation")

    by_gid: dict[str, list[int]] = {}
    for i, d in enumerate(docs):
        if d.get("global_id"):
            by_gid.setdefault(d["global_id"], []).append(i)
    linked = [(i, j) for idx in by_gid.values() for k, i in enumerate(idx) for j in idx[k + 1:] if docs[i]["camera_id"] != docs[j]["camera_id"]]
    rng.shuffle(linked)
    for i, j in linked[:n_linked]:
        add(i, j, "module2_linked_cross_camera")

    iu = np.triu_indices(len(docs), 1)
    cams = np.array([d["camera_id"] for d in docs])
    cross = cams[iu[0]] != cams[iu[1]]
    ai, bi, s = iu[0][cross], iu[1][cross], sim[iu][cross]
    edges = np.quantile(s, quantiles)
    per_bin = n_by_sim // (len(edges) - 1)
    for k in range(len(edges) - 1):
        hi_ok = s <= edges[k + 1] if k == len(edges) - 2 else s < edges[k + 1]
        pool = np.flatnonzero((s >= edges[k]) & hi_ok)
        order = list(pool)
        rng.shuffle(order)
        taken = 0
        for p in order:
            if taken >= per_bin:
                break
            i, j = int(ai[p]), int(bi[p])
            if plausible(i, j) and (min(i, j), max(i, j)) not in seen:
                add(i, j, f"similarity_q{quantiles[k]:g}_{quantiles[k + 1]:g}")
                taken += 1
    return chosen


def _site(site_file: Path) -> Any:
    from parallax.core.config import load_settings
    from parallax.core.context import Context

    return Context.from_settings(load_settings(str(site_file)))


def _spec(work: Path, accept: float, reject: float) -> Any:
    """The identity pair task with Module 2's production thresholds and every pair sent to a person."""
    from parallax.pipelines.annotation.spec import load_spec

    raw = yaml.safe_load((ROOT / f"configs/annotation/tasks/{TASK}.yaml").read_text())
    raw["proposer"]["params"] = {"accept": accept, "reject": reject}
    raw["routing"] = {"mode": "always_human"}
    path = work / "specs" / f"{TASK}.yaml"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(raw, sort_keys=False))
    return load_spec(path)


def prepare(args: argparse.Namespace) -> int:
    from parallax.pipelines.annotation.engine import run_task
    from parallax.pipelines.annotation.event_record import build_record, pair_section, scene_summary
    from parallax.pipelines.annotation.queue import build_queue
    from parallax.pipelines.annotation.records import _ref, _track_from_doc
    from parallax.pipelines.annotation.review_service import create_study

    ctx = _site(args.site)
    cal = json.loads((Path(ctx.bundle_dir("reid", "appearance")) / "calibration.json").read_text())
    accept, reject = float(cal["tau_accept"]), float(cal["tau_reject"])
    vecs = ctx.store.vectors("reid_tracklet")
    docs = [d for d in ctx.store.query("tracklet", limit=1_000_000, newest_first=False) if d["tracklet_id"] in vecs]
    x = np.stack([np.asarray(vecs[d["tracklet_id"]], dtype=np.float32) for d in docs])
    x /= np.linalg.norm(x, axis=1, keepdims=True) + 1e-9
    sim = x @ x.T
    log.info("tracklets=%d cameras=%d bundle_accept=%.4f bundle_reject=%.4f", len(docs), len({d['camera_id'] for d in docs}), accept, reject)
    pairs = sample_pairs(docs, sim, random.Random(args.seed), args.continuations, args.linked, args.by_similarity,
                         tuple(args.quantiles), [list(g) for g in (ctx.settings.reid.overlap_groups or [])])
    records, strata = [], {}
    for i, j, stratum in pairs:
        a, b = sorted((docs[i], docs[j]), key=lambda d: d["start_ts"])
        ta, tb = _track_from_doc(a), _track_from_doc(b)
        rec = build_record("tracklet_pair", [_ref(a), _ref(b)], scene_summary(a["camera_id"], ctx.settings.site, None), [ta, tb],
                           ctx.settings.data_class, ctx.settings.site, pair=pair_section(ta, tb, float(sim[i, j]), a["start_ts"], b["start_ts"]),
                           built_by={"similarity": "cosine of reid_tracklet vectors", "sampling": stratum, "seed": args.seed})
        records.append(rec)
        strata[rec["record_id"]] = stratum
    spec = _spec(args.work, accept, reject)
    got = run_task(ctx, spec, records)
    log.info("engine_run counts=%s", json.dumps(got["counts"]))
    q = build_queue(ctx, [spec], size=len(got["item_ids"]), seed=args.seed, name="p4-site-a")
    study = create_study(ctx, q["queue_id"], [args.annotator], seed=args.seed, double_fraction=0.0, name="p4-site-a")
    plan = {"study_id": study["study_id"], "queue_id": q["queue_id"], "annotator": args.annotator, "items": len(q["item_ids"]),
            "bundle_thresholds": {"accept": accept, "reject": reject, "bundle": str(ctx.bundle_dir("reid", "appearance"))},
            "strata": {s: sum(1 for v in strata.values() if v == s) for s in sorted(set(strata.values()))},
            "seed": args.seed, "created_at": time.time()}
    (args.work / "plan.json").write_text(json.dumps(plan, indent=1))
    ctx.log.append("annotation.p4_loop_prepared", "annotation_engine", {k: plan[k] for k in ("study_id", "items", "strata")})
    print(json.dumps(plan, indent=1))
    return 0


def finish(args: argparse.Namespace) -> int:
    from parallax.pipelines.annotation.engine import active_reviews, final_label_of
    from parallax.pipelines.annotation.release import build_label_release

    ctx = _site(args.site)
    plan = json.loads((args.work / "plan.json").read_text())
    study = ctx.store.get("study", plan["study_id"])
    item_ids = [a["item_id"] for a in study["assignment"][plan["annotator"]]]
    accept, reject = plan["bundle_thresholds"]["accept"], plan["bundle_thresholds"]["reject"]
    reviews = [r for iid in item_ids for r in active_reviews(ctx, iid)]
    simulated = sum(1 for r in reviews if r.get("simulated"))
    if simulated and not args.allow_simulated:
        log.error("%d reviews are simulated; a loop result needs a person's reviews", simulated)
        return 2
    rows: dict[str, tuple[float, str]] = {}
    linked_rows: list[tuple[bool, str]] = []
    labels: dict[str, int] = {}
    pending = not_sure = 0
    for iid in item_ids:
        final, how = final_label_of(ctx, iid)
        if final is None:
            # Answered "Not sure" is a decision to give no label; no answer at all is still pending.
            if active_reviews(ctx, iid):
                not_sure += 1
            else:
                pending += 1
            continue
        labels[final] = labels.get(final, 0) + 1
        if final not in LABELS:
            continue
        item = ctx.store.get("annotation_item", iid)
        rec = ctx.store.get("event_record", item["record_id"])
        rows[iid] = (float(rec["pair"]["similarity"]), final)
        ga, gb = (ctx.store.get("tracklet", r["tracklet_id"]) or {} for r in rec["unit"]["refs"])
        linked_rows.append((bool(ga.get("global_id")) and ga.get("global_id") == gb.get("global_id"), final))
    if len(rows) < 20:
        log.error("only %d reviewed pairs say same or different (%d still pending); review more first", len(rows), pending)
        return 2
    release = build_label_release(ctx, [_spec(args.work, accept, reject)], args.work / "releases", name="p4-site-a-identity-pairs")
    folds = []
    for k in (0, 1):
        fit = [v for iid, v in rows.items() if fold_of(iid) == k]
        test = [v for iid, v in rows.items() if fold_of(iid) != k]
        acc, rej = fit_thresholds(fit)
        folds.append({"fit_on": len(fit), "tested_on": len(test), "refit": {"accept": acc, "reject": rej},
                      "before": tally(test, accept, reject), "after": tally(test, acc, rej)})

    def pooled(side: str) -> dict[str, Any]:
        n = sum(f[side]["pairs"] for f in folds)
        w = sum(f[side]["wrong"] for f in folds)
        ab = sum(f[side]["abstained"] for f in folds)
        return {"pairs": n, "wrong": w, "abstained": ab, "wrong_identity_rate": round(w / n, 4), "wrong_identity_ci95": wilson(w, n),
                "abstention_rate": round(ab / n, 4)}

    m2_same = [g for linked, g in linked_rows if linked]
    m2_diff = [g for linked, g in linked_rows if not linked]
    result = {
        "site": ctx.settings.site, "study_id": plan["study_id"], "release_id": release["release_id"],
        "model": "Module 2 pairwise appearance decision (reid/appearance thresholds); the network weights are unchanged",
        "bundle": plan["bundle_thresholds"]["bundle"], "reviewed_labels": labels, "not_sure": not_sure, "pending": pending,
        "simulated_reviews": simulated, "strata": plan["strata"], "wrong_cost": WRONG_COST,
        "before_thresholds": {"accept": accept, "reject": reject}, "folds": folds,
        "pooled_held_out": {"before": pooled("before"), "after": pooled("after")},
        "refit_on_all": dict(zip(("accept", "reject"), fit_thresholds(list(rows.values())))),
        "module2_person_ids": {
            "pairs_linked": len(m2_same), "linked_but_reviewer_says_different": sum(g == "different" for g in m2_same),
            "pairs_not_linked": len(m2_diff), "not_linked_but_reviewer_says_same": sum(g == "same" for g in m2_diff),
        },
        "tradeoff_curve": tradeoff_curve(rows),
        "applied_to_site": False,
        "notes": [
            "Held out figures: each half is scored with thresholds fitted on the other half, so no pair is scored by thresholds fitted on it.",
            "Pairs were sampled by stratum, not at random, so the rates describe this reviewed sample, not all pairs on the site.",
            "The trade-off curve refits the thresholds at each cost of a wrong identity; the chosen point uses a cost of "
            f"{WRONG_COST:g} abstentions, because an abstained pair goes to the agent or a person while a wrong identity goes unnoticed.",
            "The thresholds fitted on the two halves differ, most of all the reject threshold, so the chosen point is uncertain; read it with its interval.",
        ],
        "measured_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    if simulated:
        result["notes"].insert(0, "SIMULATED reviews: this run tests the loop and is not a result.")
    same_as_applied = [p["wrong_cost"] for p in result["tradeoff_curve"] if p["thresholds_on_all"] == result["refit_on_all"]]
    result["notes"].append("Fitted on all reviewed pairs, the costs " + ", ".join(f"{c:g}" for c in same_as_applied)
                           + " give the same thresholds as the chosen cost, so the applied thresholds stand for that whole stretch of the curve.")
    if args.calibration_out and not simulated:
        result["applied_to_site"] = True
        result["site_calibration"] = args.calibration_out.resolve().relative_to(ROOT.resolve()).as_posix()
        write_site_calibration(args.calibration_out, result, Path(plan["bundle_thresholds"]["bundle"]))
        result["notes"].append(f"The thresholds refitted on all reviewed pairs are applied to the site through {result['site_calibration']} (team decision of 15 December 2026).")
    result = with_tables(result)
    ctx.store.put("retraining_loop", f"p4-{plan['study_id']}", result, ts=time.time())
    ctx.log.append("annotation.retraining_loop", "annotation_engine", {"study_id": plan["study_id"], "release_id": release["release_id"],
                                                                       "before": result["pooled_held_out"]["before"]["wrong_identity_rate"],
                                                                       "after": result["pooled_held_out"]["after"]["wrong_identity_rate"]})
    print(json.dumps(result, indent=1))
    if not simulated and args.out:
        args.out.write_text(json.dumps(result, indent=1))
        log.info("results_written %s", args.out)
    return 0


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("prepare", "finish"):
        p = sub.add_parser(name)
        p.add_argument("--site", type=Path, default=ROOT / "configs/sites/meva_a.yaml")
        p.add_argument("--work", type=Path, default=ROOT / "runs/annotation/p4_site_a")
    p = sub.choices["prepare"]
    p.add_argument("--annotator", required=True, help="Pseudonym of the account that will review, such as adm01")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--continuations", type=int, default=30)
    p.add_argument("--linked", type=int, default=30)
    p.add_argument("--by-similarity", type=int, default=90)
    p.add_argument("--quantiles", type=float, nargs="+", default=[0.5, 0.9, 0.97, 0.99, 0.997, 0.999, 1.0])
    f = sub.choices["finish"]
    f.add_argument("--out", type=Path, default=ROOT / "results/p4_retraining_loop_meva_a.json")
    f.add_argument("--allow-simulated", action="store_true")
    f.add_argument("--calibration-out", type=Path, default=None,
                   help="Write the thresholds refitted on all pairs as this site calibration file, which applies them to the site")
    args = ap.parse_args(argv)
    args.work.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    return prepare(args) if args.cmd == "prepare" else finish(args)


if __name__ == "__main__":
    sys.exit(main())
