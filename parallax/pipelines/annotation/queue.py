"""The review queue (plan Task 2.2): which items people review, in what order, and hidden gold.

Not every item can be reviewed, so the queue is sampled from the items awaiting review:

* 40 percent by model uncertainty: proposer confidence nearest one half, or the judge unsure;
* 30 percent by diversity: spread across camera and hour, rarest strata first;
* 20 percent where the model and Tier 1 disagree: the record's Tier 1 flag differs from the
  proposal, or the judge rejected the proposal;
* 10 percent at random.

A shortfall in one share is filled at random from what is left. Five percent of the queue is
hidden gold: items with a known label, used to audit annotators and to detect automation bias.
Gold items are ordinary items in every way a reviewer can see. The reasons and the gold set are
kept in the store and never leave it through ``item_payload``, which is the only function the
review screen uses to show an item.
"""

from __future__ import annotations

import random
import time
from collections import defaultdict
from typing import Any, Optional

from parallax.pipelines.annotation.event_record import view_of
from parallax.pipelines.annotation.spec import LabelTaskSpec
from parallax.pipelines.annotation.study import items_of

MODEL_SCORE_FIELDS = ("similarity", "confidence", "score")
SHARES = {"uncertainty": 0.40, "diversity": 0.30, "disagreement": 0.20, "random": 0.10}
GOLD_FRACTION = 0.05


class QueueError(RuntimeError):
    pass


def register_gold(ctx: Any, item_id: str, label: str, source: str, hidden: bool = True) -> None:
    """Mark an item as gold with its known label (from public ground truth or adjudication)."""
    if ctx.store.get("annotation_item", item_id) is None:
        raise QueueError(f"unknown item {item_id}")
    ctx.store.put("gold_item", item_id, {"item_id": item_id, "gold_label": label, "hidden": hidden, "source": source},
                  ts=time.time(), status="hidden" if hidden else "open")


class _Docs:
    """Each item's proposal, judgement and record, read from the store once per queue build."""

    def __init__(self, ctx: Any, items: list[dict[str, Any]]):
        self.p = {it["item_id"]: ctx.store.get("proposal", f"p-{it['item_id']}") for it in items}
        self.j = {it["item_id"]: ctx.store.get("judgement", f"j-{it['item_id']}") for it in items}
        self.r = {it["item_id"]: ctx.store.get("event_record", it["record_id"]) or {} for it in items}


def _uncertainty(docs: _Docs, item: dict[str, Any]) -> float:
    p = docs.p[item["item_id"]]
    j = docs.j[item["item_id"]]
    u = 1.0 - abs(float(p["confidence"]) - 0.5) * 2.0
    if p["label"] in ("unsure", "cannot_tell") or (j and j["verdict"] == "unsure"):
        u = max(u, 0.95)
    return u


def _disagrees(docs: _Docs, item: dict[str, Any]) -> bool:
    p = docs.p[item["item_id"]]
    j = docs.j[item["item_id"]]
    rec = docs.r[item["item_id"]]
    tier1 = (rec.get("tier1") or {}).get("label")
    return (tier1 is not None and tier1 != p["label"]) or bool(j and j["verdict"] == "reject")


def _stratum(docs: _Docs, item: dict[str, Any]) -> tuple[str, Optional[int]]:
    rec = docs.r[item["item_id"]]
    scene = rec.get("scene") or {}
    return (str(scene.get("camera_id")), scene.get("hour"))


def build_queue(ctx: Any, specs: list[LabelTaskSpec], size: int, seed: int = 0, name: str = "queue",
                gold_fraction: float = GOLD_FRACTION) -> dict[str, Any]:
    """Build and store a queue. Returns the public part (ids and order) and the counts."""
    rng = random.Random(seed)
    tasks = [s.name for s in specs]
    gold_ids = {g["item_id"] for g in ctx.store.query("gold_item", status="hidden", limit=1_000_000)}
    pool = [it for t in tasks for it in items_of(ctx, t, "awaiting_review") if it["item_id"] not in gold_ids]
    gold_pool = sorted(i for i in gold_ids if (ctx.store.get("annotation_item", i) or {}).get("task") in tasks)
    if not pool:
        raise QueueError(f"no items await review for {tasks}")
    docs = _Docs(ctx, pool)
    n_gold = min(len(gold_pool), round(size * gold_fraction))
    n_rest = min(len(pool), size - n_gold)
    quotas = {k: int(round(n_rest * v)) for k, v in SHARES.items()}
    quotas["random"] = n_rest - sum(v for k, v in quotas.items() if k != "random")
    left = {it["item_id"]: it for it in sorted(pool, key=lambda r: r["item_id"])}
    chosen: list[tuple[str, str]] = []

    def take(ids: list[str], reason: str, k: int) -> None:
        for iid in ids:
            if k <= 0:
                break
            if iid in left:
                del left[iid]
                chosen.append((iid, reason))
                k -= 1

    unc = sorted(left.values(), key=lambda it: (-_uncertainty(docs, it), it["item_id"]))
    take([it["item_id"] for it in unc], "uncertainty", quotas["uncertainty"])
    strata: dict[tuple, list[str]] = defaultdict(list)
    for it in left.values():
        strata[_stratum(docs, it)].append(it["item_id"])
    order = sorted(strata, key=lambda s: (len(strata[s]), str(s)))
    spread: list[str] = []
    while any(strata[s] for s in order):
        for s in order:
            if strata[s]:
                spread.append(strata[s].pop(rng.randrange(len(strata[s]))))
    take(spread, "diversity", quotas["diversity"])
    dis = sorted((it for it in left.values() if _disagrees(docs, it)), key=lambda it: it["item_id"])
    take([it["item_id"] for it in dis], "disagreement", quotas["disagreement"])
    rest = sorted(left)
    rng.shuffle(rest)
    take(rest, "random", n_rest - len(chosen))
    gold = rng.sample(gold_pool, n_gold)
    entries = chosen + [(g, "gold") for g in gold]
    rng.shuffle(entries)
    queue_id = f"q-{name}-{int(time.time() * 1000)}"
    public = {"queue_id": queue_id, "name": name, "tasks": tasks, "item_ids": [iid for iid, _ in entries], "seed": seed,
              "created_at": time.time()}
    private = {"queue_id": queue_id, "reasons": {iid: why for iid, why in entries}}
    ctx.store.put("review_queue", queue_id, public, ts=public["created_at"], status="open")
    ctx.store.put("review_queue_private", queue_id, private, ts=public["created_at"])
    counts = {r: sum(1 for _, why in entries if why == r) for r in (*SHARES, "gold")}
    ctx.log.append("annotation.queue", "annotation_engine", {"queue_id": queue_id, "tasks": tasks, "size": len(entries),
                                                             "counts": counts, "seed": seed})
    return {**public, "counts": counts}


def item_payload(ctx: Any, spec: LabelTaskSpec, item_id: str, condition: str, position: Optional[int] = None,
                 media: Optional[list[dict[str, Any]]] = None) -> dict[str, Any]:
    """What the review screen may show for one item.

    It never carries a gold flag, the reason the item was queued, its route or status. In study
    condition A it carries no proposal and no judgement, in B the proposal only, in C both.
    """
    item = ctx.store.get("annotation_item", item_id)
    if item is None:
        raise QueueError(f"unknown item {item_id}")
    record = ctx.store.get("event_record", item["record_id"])
    out: dict[str, Any] = {
        "item_id": item_id, "task": spec.name, "view": spec.view, "unit": item["unit"],
        "label_space": spec.label_space if spec.label_type != "description" else [],
        "evidence": view_of(record, spec.requires), "scene": {k: record["scene"].get(k) for k in ("camera_id", "hour", "location")},
        "media": media or [], "schema_version": item["schema_version"],
    }
    if condition == "A":
        # The blind condition shows evidence only, so scores a model computed (an appearance
        # similarity, a confidence) are left out too; they would reveal the model's opinion.
        out["evidence"] = {k: v for k, v in out["evidence"].items() if not any(m in k for m in MODEL_SCORE_FIELDS)}
    if position is not None:
        out["position"] = position
    if condition in ("B", "C"):
        # What the system decided for each tracklet. Condition A leaves it out: two equal ids would give the answer away.
        systems = []
        for k, ref in enumerate(item["unit"]["refs"]):
            doc = ctx.store.get("tracklet", ref.get("tracklet_id", "")) if ref.get("tracklet_id") else None
            if doc:
                systems.append({"track": k, "id": doc.get("global_id"), "verdict": doc.get("verdict")})
        if systems:
            out["system_labels"] = systems
        p = ctx.store.get("proposal", f"p-{item_id}")
        out["proposal"] = {"label": p["label"], "reason": p["reason"], "confidence": round(p["confidence"], 2)}
    if condition == "C":
        j = ctx.store.get("judgement", f"j-{item_id}")
        out["judge"] = {"verdict": j["verdict"], "reason": j["reason"]}
    return out
