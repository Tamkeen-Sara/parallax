"""Measure the Module 1 anomaly tasks against public ground truth, per dataset and per gold class.

The engine's own ``measure_task`` compares labels exactly, which does not fit Avenue, whose gold
is only normal or abnormal. Here a proposal is judged on two scales:

* binary: any anomaly class counts as abnormal, ``normal`` counts as normal. This is the scale
  both datasets support, and the one an operator cares about first (is something wrong here).
* exact: the proposed class equals the gold class. It is reported only where the gold names the
  kind of anomaly (Le2i falls).

The judge is measured on the binary scale with the protocol of ``judge_eval``: agreement,
false accept rate (of the wrong proposals the judge ruled on, the share it accepted), false
reject rate and unsure rate. Every rate comes with its sample size and a 95 percent Wilson
interval, because these samples are small. Anomaly labels are never auto accepted, so these
numbers describe quality and do not change routing.
"""

from __future__ import annotations

import math
from collections import Counter
from typing import Any, Callable, Optional

from parallax.core.labels import NORMAL
from parallax.pipelines.annotation.study import items_of

ABSTAIN = ("unsure", "cannot_tell")


def wilson(k: int, n: int, z: float = 1.96) -> Optional[list[float]]:
    """The 95 percent Wilson score interval for ``k`` successes in ``n`` trials."""
    if n == 0:
        return None
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(max(0.0, c - h), 4), round(min(1.0, c + h), 4)]


def binary_correct(proposed: str, gold: str) -> bool:
    return (proposed not in (NORMAL, *ABSTAIN)) == (gold != NORMAL) and proposed not in ABSTAIN


def exact_correct(proposed: str, gold: str) -> bool:
    return proposed == gold


def _rate(k: int, n: int) -> dict[str, Any]:
    return {"k": k, "n": n, "rate": (k / n) if n else None, "ci95": wilson(k, n)}


def measure_anomaly(ctx: Any, task: str, gold: dict[str, dict[str, Any]], dataset: Optional[str] = None,
                    exact: bool = False) -> dict[str, Any]:
    """Proposer and judge numbers for one task over the items that have gold, optionally for one dataset.

    ``gold`` maps the record id the engine ran on to ``{"gold": class, "dataset": name, ...}``.
    """
    correct_fn: Callable[[str, str], bool] = exact_correct if exact else binary_correct
    rows = []
    for item in items_of(ctx, task):
        g = gold.get(item["record_id"])
        if g is None or (dataset and g["dataset"] != dataset):
            continue
        p = ctx.store.get("proposal", f"p-{item['item_id']}")
        j = ctx.store.get("judgement", f"j-{item['item_id']}")
        rows.append({"gold": g["gold"], "proposed": p["label"], "confidence": p["confidence"], "verdict": j["verdict"],
                     "judge": j["judge"], "correct": correct_fn(p["label"], g["gold"])})
    n = len(rows)
    if not n:
        return {"task": task, "dataset": dataset, "items": 0}
    by_class = {}
    for cls in sorted({r["gold"] for r in rows}):
        sub = [r for r in rows if r["gold"] == cls]
        by_class[cls] = {**_rate(sum(r["correct"] for r in sub), len(sub)),
                         "proposed_counts": dict(sorted(Counter(r["proposed"] for r in sub).items()))}
    abnormal = [r for r in rows if r["gold"] != NORMAL]
    flagged = [r for r in rows if r["proposed"] not in (NORMAL, *ABSTAIN)]
    out = {
        "task": task, "dataset": dataset or "all", "scale": "exact class" if exact else "binary (any anomaly vs normal)",
        "items": n,
        "gold_counts": dict(sorted(Counter(r["gold"] for r in rows).items())),
        "proposer": {
            "accuracy": _rate(sum(r["correct"] for r in rows), n),
            "by_gold_class": by_class,
            "abstain_rate": _rate(sum(r["proposed"] in ABSTAIN for r in rows), n),
            "precision_of_flagged": _rate(sum(r["gold"] != NORMAL for r in flagged), len(flagged)),
            "recall_of_abnormal": _rate(sum(r["proposed"] not in (NORMAL, *ABSTAIN) for r in abnormal), len(abnormal)),
        },
    }
    # The judge is rules plus the model judge, as in production: a rule rejection counts as a verdict.
    ruled = [r for r in rows if r["verdict"] in ("accept", "reject")]
    wrong = [r for r in ruled if not r["correct"]]
    out["judge"] = {
        "judges": sorted({r["judge"] for r in rows}),
        "model_judged_items": sum(r["judge"] != "rules" for r in rows),
        "rules_decided_items": sum(r["judge"] == "rules" for r in rows),
        "agreement": _rate(sum((r["verdict"] == "accept") == r["correct"] for r in ruled), len(ruled)),
        "false_accept_rate": _rate(sum(r["verdict"] == "accept" for r in wrong), len(wrong)),
        "false_reject_rate": _rate(sum(r["verdict"] == "reject" for r in ruled if r["correct"]), sum(r["correct"] for r in ruled)),
        "unsure_rate": _rate(sum(r["verdict"] == "unsure" for r in rows), n),
        "verdicts": dict(sorted(Counter(r["verdict"] for r in rows).items())),
    }
    out["auto_accept_allowed"] = False
    out["note"] = "anomaly labels are always decided by a person; these numbers describe quality only"
    return out
