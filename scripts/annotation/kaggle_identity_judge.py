"""Measure a model judge for identity pairs on public CHIRLA pairs, with the model run on Kaggle.

Run ``scripts/annotation/run_identity_pairs.py`` first; it builds the store copy this script uses.
Then:

1. The same 600 public CHIRLA pairs are exported with one stored crop per tracklet (CHIRLA is CC
   BY 4.0 public data, so it may go to Kaggle; the export refuses anything that is not public).
2. A Kaggle GPU runs InternVL3.5 as the judge of Module 2's proposals and writes answers.jsonl.
3. The answers are imported through the engine as the ``identity_pair_vlm`` task, and the judge
   is measured with the protocol of plan Task 1.8. The table goes into
   results/annotation_engine.json under ``judges``.

Run it from a shell where the ``kaggle`` command works (PowerShell with the virtual environment
active on Windows). Pass ``--answers`` to skip Kaggle and import answers downloaded earlier.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from parallax.core.config import Settings, StoreConfig  # noqa: E402
from parallax.core.context import Context  # noqa: E402
from parallax.pipelines.annotation.backends import RecordedBackend  # noqa: E402
from parallax.pipelines.annotation.engine import run_task  # noqa: E402
from parallax.pipelines.annotation.judge_eval import evaluate_judge  # noqa: E402
from parallax.pipelines.annotation.kaggle_batch import export_batch, run_remote  # noqa: E402
from parallax.pipelines.annotation.records import pair_records_from_store, thumb_images  # noqa: E402
from parallax.pipelines.annotation.spec import load_spec  # noqa: E402
from parallax.pipelines.annotation.study import measure_task  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--work", type=Path, default=ROOT / "runs/annotation/identity_pairs")
    ap.add_argument("--evidence", type=Path, default=ROOT / "runs/campus/evidence")
    ap.add_argument("--calibration", type=Path, default=ROOT / "runs/calibration/reid_campus.json")
    ap.add_argument("--pairs", type=int, default=600)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--answers", type=Path, default=None, help="answers.jsonl from an earlier Kaggle run")
    ap.add_argument("--batch-slug", default="tamkeensara/parallax-annotation-batch")
    ap.add_argument("--code-slug", default="tamkeensara/parallax-code")
    ap.add_argument("--kernel-slug", default="tamkeensara/parallax-annotate")
    ap.add_argument("--out", type=Path, default=ROOT / "results/annotation_engine.json")
    args = ap.parse_args(argv)

    db = args.work / "store.db"
    if not db.exists():
        print("run scripts/annotation/run_identity_pairs.py first", file=sys.stderr)
        return 2
    ctx = Context.from_settings(Settings(site="campus", data_class="public", store=StoreConfig(
        url=f"sqlite:///{db.as_posix()}", evidence_dir=str(args.evidence), eventlog_path=str(args.work / "eventlog.jsonl"),
        artifacts_dir=str(ROOT / "artifacts"))))
    cal = json.loads(args.calibration.read_text())
    raw = yaml.safe_load((ROOT / "configs/annotation/tasks/identity_pair_vlm.yaml").read_text())
    raw["proposer"]["params"].update({"accept": cal["tau_accept"], "reject": cal["tau_reject"]})
    spec_path = args.work / "identity_pair_vlm.yaml"
    spec_path.write_text(yaml.safe_dump(raw, sort_keys=False))
    spec = load_spec(spec_path)
    records, gold = pair_records_from_store(ctx, max_pairs=args.pairs, seed=args.seed, data_class="public")

    answers = args.answers
    if answers is None:
        batch = export_batch([spec], records, args.work / "batch", images=thumb_images(ctx),
                             prompt_dir=ROOT / "configs/annotation/prompts")
        print(f"exported {batch['records']} public pairs with {batch['images']} crops")
        res = run_remote(batch["dir"], args.batch_slug, args.code_slug, args.kernel_slug, args.work / "kaggle")
        print(json.dumps(res))
        if not res.get("answers"):
            print("the Kaggle run produced no answers.jsonl; check the kernel log", file=sys.stderr)
            return 1
        answers = Path(res["answers"])

    rec = RecordedBackend.from_jsonl(answers)
    run_task(ctx, spec, records, backends={"judge": rec})
    table = evaluate_judge(ctx, spec, gold, "chirla-cross-camera-pairs")
    m = measure_task(ctx, spec, gold)
    data = json.loads(args.out.read_text()) if args.out.exists() else {}
    data.setdefault("judges", {})["identity_pair_vlm"] = {
        **{k: v for k, v in table.items() if k != "measured_at"},
        "proposer_accuracy_committed": m.get("proposer_accuracy_committed"),
        "note": "Judge OpenGVLab/InternVL3_5-4B-HF run on a Kaggle GPU over one stored crop per tracklet; "
                "proposer is Module 2's calibrated decision; gold is CHIRLA identities.",
    }
    args.out.write_text(json.dumps(data, indent=1, sort_keys=True, default=str))
    print(json.dumps({k: table[k] for k in ("items", "agreement", "false_accept_rate", "false_reject_rate",
                                             "unsure_rate", "auto_accept_allowed", "reason")}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
