"""Format check of the ``unknown_cluster`` task on Avenue clips. There is no gold for this task.

``unknown_cluster`` is a naming task: open-set discovery groups clips of an unnamed kind of event
and a person names the cluster. No public dataset has names for such clusters, so nothing here is
an accuracy. The check runs the shipped spec (rule proposer ``keep_unknown``, rule judge) over
the Avenue clips that the anomaly measurement already built (``kaggle_anomaly_public.py`` writes
``records.jsonl`` and ``gold.json``) and reports what the engine produced: that every item became
a valid schema label of class ``unknown`` with a severity, how the judge rules ruled, and that
the task stays always human. It uses only abnormal Avenue windows, since those are the clips an
open-set detector would hand to this task.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from parallax.core.config import Settings, StoreConfig  # noqa: E402
from parallax.core.context import Context  # noqa: E402
from parallax.core.labels import validate_label  # noqa: E402
from parallax.pipelines.annotation.engine import run_task  # noqa: E402
from parallax.pipelines.annotation.spec import load_spec  # noqa: E402
from parallax.pipelines.annotation.study import items_of  # noqa: E402
from parallax.pipelines.data.common import read_jsonl  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--records-dir", type=Path, default=ROOT / "runs/annotation/anomaly_public")
    ap.add_argument("--work", type=Path, default=ROOT / "runs/annotation/unknown_cluster")
    ap.add_argument("--out", type=Path, default=ROOT / "results/annotation_engine.json")
    ap.add_argument("--no-write", action="store_true")
    args = ap.parse_args(argv)
    args.work.mkdir(parents=True, exist_ok=True)
    records = read_jsonl(args.records_dir / "records.jsonl")
    gold = json.loads((args.records_dir / "gold.json").read_text())
    avenue = [r for r in records if gold[r["record_id"]]["dataset"] == "cuhk_avenue" and gold[r["record_id"]]["gold"] == "unknown"]
    db = args.work / "store.db"
    if db.exists():
        db.unlink()
    ctx = Context.from_settings(Settings(site="public", data_class="public", store=StoreConfig(
        url=f"sqlite:///{db.as_posix()}", evidence_dir=str(args.work / "evidence"), eventlog_path=str(args.work / "eventlog.jsonl"),
        artifacts_dir=str(ROOT / "artifacts"))))
    spec = load_spec(ROOT / "configs/annotation/tasks/unknown_cluster.yaml")
    res = run_task(ctx, spec, avenue)
    valid, errors = 0, Counter()
    verdicts, labels, routes = Counter(), Counter(), Counter()
    for item in items_of(ctx, spec.name):
        p = ctx.store.get("proposal", f"p-{item['item_id']}")
        j = ctx.store.get("judgement", f"j-{item['item_id']}")
        labels[p["label"]] += 1
        verdicts[j["verdict"]] += 1
        routes[item["status"]] += 1
        for f in j["rules_failed"]:
            errors[f["rule"]] += 1
        try:
            validate_label(p["label_record"], "unknown_cluster format check")
            valid += 1
        except Exception as exc:  # noqa: BLE001  (the point of the check is to count invalid labels)
            errors[f"invalid_label: {exc}"] += 1
    table = {"unknown_cluster": {
        "dataset": "CUHK Avenue abnormal 10 second windows (public)", "items": len(avenue), "gold": "none (no public dataset names open-set clusters)",
        "engine_counts": res["counts"], "valid_schema_labels": valid, "label_distribution": dict(labels),
        "judge_verdicts": dict(verdicts), "judge_rule_failures": dict(errors), "routes": dict(routes),
        "proposer": "rule keep_unknown: keeps the unknown class open-set discovery assigned, so it has no accuracy to measure",
        "note": "format check only; naming quality needs people, and the task is always human",
        "setup": {"measured_at": time.strftime("%Y-%m-%d %H:%M:%S")}}}
    print(json.dumps(table, indent=1))
    if not args.no_write:
        data = json.loads(args.out.read_text()) if args.out.exists() else {}
        data.setdefault("tasks", {}).update(table)
        args.out.write_text(json.dumps(data, indent=1, sort_keys=True, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
