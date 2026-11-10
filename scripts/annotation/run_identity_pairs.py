"""Run the identity pair label task on public CHIRLA tracklets and write results/annotation_engine.json.

The tracklets come from an earlier live run of the campus demonstration site (CHIRLA office
cameras with ground truth identities, CC BY 4.0), whose store holds Module 2's appearance vectors
from the CLIP-ReID bundle. The store is copied first, so the original run is not changed.

What is real here: the proposer is Module 2's own decision (appearance similarity against the
site's calibrated accept and reject thresholds), the judge is the rule checks, and the gold labels
are CHIRLA's identities. What is not: the reviews are the simulated annotator, so the review
columns test the measurement path and are not human annotation results. The script says so in
the output file.

Usage:
    python scripts/annotation/run_identity_pairs.py --store runs/campus/parallax.db \
        --calibration runs/calibration/reid_campus.json --out results/annotation_engine.json
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from parallax.core.config import Settings, StoreConfig  # noqa: E402
from parallax.core.context import Context  # noqa: E402
from parallax.pipelines.annotation.engine import run_task  # noqa: E402
from parallax.pipelines.annotation.records import pair_records_from_store  # noqa: E402
from parallax.pipelines.annotation.spec import load_spec  # noqa: E402
from parallax.pipelines.annotation.study import measure_task, simulate_task_review  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--store", type=Path, default=ROOT / "runs/campus/parallax.db")
    ap.add_argument("--calibration", type=Path, default=ROOT / "runs/calibration/reid_campus.json")
    ap.add_argument("--work", type=Path, default=ROOT / "runs/annotation/identity_pairs")
    ap.add_argument("--out", type=Path, default=ROOT / "results/annotation_engine.json")
    ap.add_argument("--pairs", type=int, default=600)
    ap.add_argument("--error-rate", type=float, default=0.10)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)

    if args.work.exists():
        shutil.rmtree(args.work)
    args.work.mkdir(parents=True)
    db = args.work / "store.db"
    shutil.copy(args.store, db)
    settings = Settings(site="campus", data_class="public",
                        store=StoreConfig(url=f"sqlite:///{db.as_posix()}", evidence_dir=str(args.work / "ev"),
                                          eventlog_path=str(args.work / "eventlog.jsonl"), artifacts_dir=str(ROOT / "artifacts")))
    ctx = Context.from_settings(settings)
    cal = json.loads(args.calibration.read_text())
    spec = load_spec(ROOT / "configs/annotation/tasks/identity_pair.yaml")
    spec.proposer.params.update({"accept": cal["tau_accept"], "reject": cal["tau_reject"]})

    records, gold = pair_records_from_store(ctx, max_pairs=args.pairs, seed=args.seed, data_class="public")
    res = run_task(ctx, spec, records)
    sim = simulate_task_review(ctx, spec, gold, args.error_rate, args.seed)
    m = measure_task(ctx, spec, gold)
    entry = {
        **m,
        "dataset": "CHIRLA office cameras cam01 to cam03 (public, CC BY 4.0), cross-camera tracklet pairs",
        "pairs": len(records), "pairs_with_gold": len(gold), "same_pairs": sum(v == "same" for v in gold.values()),
        "proposer": f"Module 2 appearance decision, {cal.get('embedder')}, accept {cal['tau_accept']}, reject {cal['tau_reject']}",
        "judge": "rule checks: " + ", ".join(spec.judge_rules),
        "engine_counts": res["counts"],
        "simulated_review": {"error_rate": args.error_rate, "seed": args.seed, "counts": sim,
                             "note": "Review columns come from the simulated annotator and test the measurement path only. "
                                     "They are not human annotation results."},
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    data = json.loads(args.out.read_text()) if args.out.exists() else {}
    data.setdefault("title", "Annotation engine on public data")
    data.setdefault("description", "Per task proposer and judge measurements against public ground truth. "
                                   "Simulated reviews are marked as such and are never reported as annotation results.")
    data.setdefault("tasks", {})["identity_pair"] = entry
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(data, indent=1, sort_keys=True, default=str))
    keys = ("proposer_accuracy", "judge_accuracy", "judge_false_accept_rate", "judge_unsure_rate", "final_kappa")
    print(json.dumps({k: entry.get(k) for k in keys} | {"pairs_with_gold": len(gold)}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
