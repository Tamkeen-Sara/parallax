"""Simulated review of engine items, and the per-task measurements the study reports.

``simulate_task_review`` answers awaiting items from gold labels with the same annotator model
as ``parallax.pipelines.data.simulate`` (right with probability one minus the error rate,
otherwise another label chosen uniformly), and writes its answers through ``submit_review``,
exactly as the review screen will. Its numbers test the measurement code; they are never
annotation results.

``measure_task`` computes, for one task, against gold labels: proposer accuracy, judge
accuracy and false accept rate, the accepted, edited and rejected rates, gold accuracy and
Cohen's kappa of the final labels, the share accepted when the proposal was wrong (automation
bias), and the error taxonomy counts from the refinement loop.
"""

from __future__ import annotations

import math
import random
from collections import Counter
from typing import Any, Optional

from parallax.pipelines.annotation.engine import final_label_of, submit_review
from parallax.pipelines.annotation.spec import LabelTaskSpec
from parallax.pipelines.data.measure import agreement, cohen_kappa

MEDIAN_SECONDS = {"accepted": 4.0, "rejected": 5.0, "edited": 12.0, "unsure": 8.0}


def items_of(ctx: Any, task: str, status: Optional[str] = None) -> list[dict[str, Any]]:
    rows = [r for r in ctx.store.query("annotation_item", limit=1_000_000, newest_first=False) if r["task"] == task]
    return [r for r in rows if status is None or r["status"] == status]


def simulate_task_review(ctx: Any, spec: LabelTaskSpec, gold: dict[str, str], error_rate: float, seed: int = 0,
                         annotator: str = "sim-annotator", condition: str = "B") -> dict[str, int]:
    """Answer every awaiting item whose record has a gold label. ``gold`` maps record id to label."""
    rng = random.Random(seed)
    space = spec.label_space
    counts: Counter = Counter()
    for item in sorted(items_of(ctx, spec.name, "awaiting_review"), key=lambda r: r["item_id"]):
        g = gold.get(item["record_id"])
        if g is None:
            counts["no_gold"] += 1
            continue
        answer = g if rng.random() >= error_rate else rng.choice([x for x in space if x != g])
        proposed = ctx.store.get("proposal", f"p-{item['item_id']}")["label"]
        if answer == proposed:
            action, final = "accepted", None
        elif spec.is_anomaly and answer == "normal":
            action, final = "rejected", None
        else:
            action, final = "edited", answer
        secs = rng.lognormvariate(math.log(MEDIAN_SECONDS[action]), 0.4)
        submit_review(ctx, spec, item["item_id"], annotator, action, final, secs, condition, simulated=True,
                      screen_version="simulated")
        counts[action] += 1
    return dict(counts)


def measure_task(ctx: Any, spec: LabelTaskSpec, gold: dict[str, str]) -> dict[str, Any]:
    """Measurements for one task over the items that have a gold label."""
    from parallax.pipelines.annotation.refine import classify_reviews

    rows = []
    for item in items_of(ctx, spec.name):
        g = gold.get(item["record_id"])
        if g is None:
            continue
        p = ctx.store.get("proposal", f"p-{item['item_id']}")
        j = ctx.store.get("judgement", f"j-{item['item_id']}")
        final, how = final_label_of(ctx, item["item_id"])
        reviews = [r for r in ctx.store.query("review", status=item["item_id"], limit=1000) if not r.get("adjudication")]
        rows.append({"item": item, "gold": g, "proposed": p["label"], "judge": j["verdict"], "final": final, "how": how,
                     "action": reviews[-1]["action"] if reviews else None, "seconds": reviews[-1]["seconds"] if reviews else None})
    n = len(rows)
    if not n:
        return {"task": spec.name, "items_with_gold": 0}
    correct = [r["proposed"] == r["gold"] for r in rows]
    judged = [r for r in rows if r["judge"] in ("accept", "reject")]
    wrong = [r for r in judged if r["proposed"] != r["gold"]]
    # Items whose final label is known (a rejection outside anomaly tasks leaves no label).
    decided = [r for r in rows if r["final"] is not None]
    finals = [r["final"] for r in decided]
    golds = [r["gold"] for r in decided]
    actions = Counter(r["action"] for r in rows if r["action"])
    reviewed = sum(actions.values())
    secs = sorted(r["seconds"] for r in rows if r["seconds"] is not None)
    abstain = {"unsure", "cannot_tell"}
    committed = [r for r in rows if r["proposed"] not in abstain]
    return {
        "task": spec.name,
        "items_with_gold": n,
        "proposer_accuracy": sum(correct) / n,
        # Abstaining is allowed and rewarded, so accuracy is also given on committed answers only.
        "proposer_abstain_rate": 1 - len(committed) / n,
        "proposer_accuracy_committed": (sum(r["proposed"] == r["gold"] for r in committed) / len(committed)) if committed else None,
        "judge_accuracy": (sum((r["judge"] == "accept") == (r["proposed"] == r["gold"]) for r in judged) / len(judged)) if judged else None,
        # Of the wrong proposals the judge ruled on, the share it accepted: the dangerous number.
        "judge_false_accept_rate": (sum(r["judge"] == "accept" for r in wrong) / len(wrong)) if wrong else 0.0,
        "judge_unsure_rate": sum(r["judge"] == "unsure" for r in rows) / n,
        "auto_accepted": sum(r["how"] == "auto" for r in rows),
        "auto_accepted_wrong": sum(r["how"] == "auto" and r["proposed"] != r["gold"] for r in rows),
        "actions": dict(actions),
        "action_rates": {a: c / reviewed for a, c in actions.items()} if reviewed else {},
        "accepted_when_wrong": sum(r["action"] == "accepted" and r["proposed"] != r["gold"] for r in rows),
        "final_gold_accuracy": agreement(finals, golds) if decided else None,
        "final_kappa": cohen_kappa(finals, golds) if decided else None,
        "median_seconds": secs[len(secs) // 2] if secs else None,
        "error_taxonomy": dict(classify_reviews(ctx, spec)["counts"]),
    }
