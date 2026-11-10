"""The judge protocol (plan Task 1.8): measure each judge per task on public data before trusting it.

For one task, over items with gold labels from a public dataset, it reports:

* agreement: how often the judge's accept or reject matches whether the proposal was right;
* the false accept rate: of the wrong proposals the judge ruled on, the share it accepted. This
  is the dangerous number, because an accepted wrong label skips the person;
* the false reject and unsure rates;
* the same numbers by proposer confidence band, since a judge may only be trustworthy above some
  confidence.

The result is stored as a ``judge_eval`` document, which routing reads. A task may auto accept
only if its spec allows it and this measured false accept rate is at or below the spec's
threshold, written before the run. Campus items are never used here: the threshold is set on
public data, and campus labels are always measured against people.
"""

from __future__ import annotations

import time
from typing import Any, Optional

from parallax.pipelines.annotation.spec import LabelTaskSpec
from parallax.pipelines.annotation.study import items_of

BANDS = ((0.0, 0.5), (0.5, 0.7), (0.7, 0.9), (0.9, 1.01))


class JudgeEvalError(RuntimeError):
    pass


def _rates(rows: list[dict[str, Any]]) -> dict[str, Any]:
    ruled = [r for r in rows if r["verdict"] in ("accept", "reject")]
    wrong = [r for r in ruled if not r["correct"]]
    right = [r for r in ruled if r["correct"]]
    return {
        "items": len(rows),
        "agreement": (sum((r["verdict"] == "accept") == r["correct"] for r in ruled) / len(ruled)) if ruled else None,
        "false_accept_rate": (sum(r["verdict"] == "accept" for r in wrong) / len(wrong)) if wrong else 0.0,
        "false_reject_rate": (sum(r["verdict"] == "reject" for r in right) / len(right)) if right else 0.0,
        "unsure_rate": (sum(r["verdict"] == "unsure" for r in rows) / len(rows)) if rows else None,
        "wrong_proposals_ruled": len(wrong),
    }


def evaluate_judge(ctx: Any, spec: LabelTaskSpec, gold: dict[str, str], dataset: str, store_result: bool = True) -> dict[str, Any]:
    rows = []
    skipped_campus = 0
    for item in items_of(ctx, spec.name):
        if item["data_class"] != "public":
            skipped_campus += 1
            continue
        g = gold.get(item["record_id"])
        if g is None:
            continue
        p = ctx.store.get("proposal", f"p-{item['item_id']}")
        j = ctx.store.get("judgement", f"j-{item['item_id']}")
        rows.append({"correct": p["label"] == g, "verdict": j["verdict"], "confidence": p["confidence"], "judge": j["judge"]})
    if not rows:
        raise JudgeEvalError(f"no public items with gold labels for task {spec.name}"
                             + (f" ({skipped_campus} campus items were left out on purpose)" if skipped_campus else ""))
    overall = _rates(rows)
    bands = []
    for lo, hi in BANDS:
        sub = [r for r in rows if lo <= r["confidence"] < hi]
        if sub:
            bands.append({"confidence": f"{lo:.1f} to {min(hi, 1.0):.1f}", **_rates(sub)})
    threshold = spec.max_false_accept
    allowed = spec.routing == "auto_accept" and not spec.is_anomaly and threshold is not None \
        and overall["false_accept_rate"] <= threshold and overall["wrong_proposals_ruled"] > 0
    result = {
        "task": spec.name, "dataset": dataset, "judges": sorted({r["judge"] for r in rows}), **overall,
        "by_confidence": bands, "threshold": threshold, "routing_requested": spec.routing,
        "auto_accept_allowed": allowed,
        "reason": _reason(spec, overall, threshold, allowed), "measured_at": time.time(),
    }
    if store_result:
        ctx.store.put("judge_eval", f"{spec.name}@{dataset}@{int(result['measured_at'])}", result,
                      ts=result["measured_at"], status=spec.name)
        ctx.log.append("annotation.judge_eval", "annotation_engine", {k: result[k] for k in (
            "task", "dataset", "items", "agreement", "false_accept_rate", "threshold", "auto_accept_allowed")})
    return result


def _reason(spec: LabelTaskSpec, overall: dict[str, Any], threshold: Optional[float], allowed: bool) -> str:
    if spec.is_anomaly:
        return "anomaly labels never auto accept"
    if spec.routing != "auto_accept":
        return "the spec routes every item to a person"
    if overall["wrong_proposals_ruled"] == 0:
        return "no wrong proposals were ruled on, so the false accept rate is not yet measured"
    if not allowed:
        return f"false accept rate {overall['false_accept_rate']:.3f} is above the threshold {threshold:.3f}; items stay with people"
    return f"false accept rate {overall['false_accept_rate']:.3f} is within the threshold {threshold:.3f}"
