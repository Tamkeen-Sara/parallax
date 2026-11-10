"""The annotation study behind the review screen (plan Task 2.3).

A study takes one review queue and a list of annotator pseudonyms and fixes, with a stored seed:

* which annotator reviews which item: items are dealt round robin, and a share of them
  (``double_fraction``) also goes to the next annotator, so agreement can be measured;
* in which condition each annotator sees each item, by a Latin square over three item blocks:
  annotator k sees block b in condition ``CONDITIONS[(b + k) % 3]``. Every annotator works in all
  three conditions, and no annotator ever sees one item in two conditions, because each item is
  assigned to an annotator at most once.

Conditions: A shows the evidence only, B adds the model's proposal, C adds the judge's verdict.
The item order never changes during a session, and an annotator sees the position in the queue,
never why an item is there or whether it is gold.

Time per item is the sum of the gaps between input events, where any gap longer than
``IDLE_SECONDS`` (60) counts as idle and is left out. Every action is written to the event log,
and an annotator can undo their own last action.
"""

from __future__ import annotations

import csv
import random
import statistics
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Optional, Sequence

from parallax.pipelines.annotation.engine import active_reviews, submit_review
from parallax.pipelines.annotation.queue import item_payload
from parallax.pipelines.annotation.spec import LabelTaskSpec
from parallax.pipelines.data.measure import agreement, cohen_kappa

CONDITIONS = ("A", "B", "C")
IDLE_SECONDS = 60.0
SCREEN_VERSION = "review-screen-1"


class StudyError(RuntimeError):
    pass


def active_seconds(event_times_ms: Sequence[float], idle_seconds: float = IDLE_SECONDS) -> tuple[float, float]:
    """(active, idle) seconds from input event times. A gap over ``idle_seconds`` is idle."""
    t = sorted(float(x) / 1000.0 for x in event_times_ms)
    active = idle = 0.0
    for a, b in zip(t, t[1:]):
        gap = b - a
        if gap > idle_seconds:
            idle += gap
        else:
            active += gap
    return round(active, 3), round(idle, 3)


def latin_square(n_annotators: int) -> list[list[str]]:
    return [[CONDITIONS[(b + k) % 3] for b in range(3)] for k in range(n_annotators)]


def create_study(ctx: Any, queue_id: str, annotators: list[str], seed: int = 0, double_fraction: float = 0.2,
                 name: str = "study") -> dict[str, Any]:
    queue = ctx.store.get("review_queue", queue_id)
    if queue is None:
        raise StudyError(f"unknown queue {queue_id}")
    if len(set(annotators)) != len(annotators) or not annotators:
        raise StudyError("give one or more distinct annotator pseudonyms")
    rng = random.Random(seed)
    square = latin_square(len(annotators))
    assignment: dict[str, list[dict[str, Any]]] = {a: [] for a in annotators}
    doubles = 0
    for i, iid in enumerate(queue["item_ids"]):
        # Items are dealt round robin, so the block must cycle with the round, not with the item
        # index; otherwise each annotator's own items would all fall in one block and one condition.
        block = (i // len(annotators)) % 3
        owners = [i % len(annotators)]
        if len(annotators) > 1 and rng.random() < double_fraction:
            owners.append((i + 1) % len(annotators))
            doubles += 1
        for k in owners:
            assignment[annotators[k]].append({"item_id": iid, "condition": square[k][block], "position": i + 1})
    study = {"study_id": f"s-{name}-{int(time.time() * 1000)}", "queue_id": queue_id, "tasks": queue["tasks"],
             "annotators": annotators, "seed": seed, "double_fraction": double_fraction, "latin_square": square,
             "assignment": assignment, "double_items": doubles, "created_at": time.time(), "idle_seconds": IDLE_SECONDS}
    ctx.store.put("study", study["study_id"], study, ts=study["created_at"], status="open")
    ctx.log.append("annotation.study_created", "annotation_engine", {
        "study_id": study["study_id"], "queue_id": queue_id, "annotators": annotators, "seed": seed,
        "items": len(queue["item_ids"]), "double_items": doubles})
    return study


def _study(ctx: Any, study_id: str) -> dict[str, Any]:
    s = ctx.store.get("study", study_id)
    if s is None:
        raise StudyError(f"unknown study {study_id}")
    return s


def _mine(ctx: Any, iid: str, annotator: str, study_id: str) -> list[dict[str, Any]]:
    return [r for r in active_reviews(ctx, iid) if r["annotator"] == annotator and r.get("study_id") == study_id]


def next_item(ctx: Any, specs: dict[str, LabelTaskSpec], study_id: str, annotator: str,
              media: Optional[Any] = None) -> Optional[dict[str, Any]]:
    """The caller's next item, or None when their share is done. Order never changes."""
    s = _study(ctx, study_id)
    mine = s["assignment"].get(annotator)
    if mine is None:
        raise StudyError(f"{annotator} has no items in study {study_id}")
    done = 0
    for a in mine:
        if _mine(ctx, a["item_id"], annotator, study_id):
            done += 1
            continue
        task = ctx.store.get("annotation_item", a["item_id"])["task"]
        payload = item_payload(ctx, specs[task], a["item_id"], a["condition"], position=a["position"],
                               media=media(a["item_id"]) if media else None)
        payload.update({"study_id": study_id, "completed": done, "total": len(mine)})
        return payload
    return None


def submit(ctx: Any, specs: dict[str, LabelTaskSpec], study_id: str, annotator: str, item_id: str, action: str,
           final_label: Optional[str], event_times_ms: Sequence[float], replays: int = 0,
           error_category: Optional[str] = None, note: str = "", simulated: bool = False,
           time_range: Optional[dict[str, float]] = None) -> dict[str, Any]:
    """Record one decision. ``time_range`` is an event clip's corrected start and end, in seconds."""
    s = _study(ctx, study_id)
    slot = next((a for a in s["assignment"].get(annotator, []) if a["item_id"] == item_id), None)
    if slot is None:
        raise StudyError(f"item {item_id} is not assigned to {annotator}")
    if _mine(ctx, item_id, annotator, study_id):
        raise StudyError("this item already has your decision; undo it first to change it")
    active, idle = active_seconds(event_times_ms)
    task = ctx.store.get("annotation_item", item_id)["task"]
    if time_range is not None and not (0 <= float(time_range["start_s"]) < float(time_range["end_s"])):
        raise StudyError("a corrected range needs 0 <= start_s < end_s")
    review = submit_review(ctx, specs[task], item_id, annotator, action, final_label, active, slot["condition"], replays,
                           error_category, note, simulated, "simulated" if simulated else SCREEN_VERSION,
                           study_id=study_id, idle_seconds=idle)
    if time_range is not None:
        review["time_range"] = {"start_s": float(time_range["start_s"]), "end_s": float(time_range["end_s"])}
        ctx.store.put("review", review["review_id"], review, ts=review["ts"], status=item_id)
    return review


def undo_last(ctx: Any, study_id: str, annotator: str) -> Optional[dict[str, Any]]:
    """Undo the caller's most recent decision in this study. Returns it, or None if there is none."""
    s = _study(ctx, study_id)
    mine = []
    for a in s["assignment"].get(annotator, []):
        mine += _mine(ctx, a["item_id"], annotator, study_id)
    if not mine:
        return None
    last = max(mine, key=lambda r: r["ts"])
    last["undone"] = True
    ctx.store.put("review", last["review_id"], last, ts=last["ts"], status=last["item_id"])
    item = ctx.store.get("annotation_item", last["item_id"])
    item["status"] = "reviewed" if active_reviews(ctx, last["item_id"]) else "awaiting_review"
    ctx.store.put("annotation_item", item["item_id"], item, ts=item["created_at"], status=item["status"])
    ctx.log.append("annotation.undo", "annotation_engine", {"review_id": last["review_id"], "item_id": last["item_id"],
                                                            "annotator": annotator, "study_id": study_id})
    return last


def disagreements(ctx: Any, study_id: str) -> list[dict[str, Any]]:
    """Items an adjudicator must settle, none of which has been settled yet.

    Two kinds: doubly annotated items whose annotators chose different labels, and items where
    any annotator pressed "Not sure". An unsure item has no other path to a final label.
    """
    s = _study(ctx, study_id)
    owners: dict[str, list[str]] = defaultdict(list)
    for annotator, slots in s["assignment"].items():
        for a in slots:
            owners[a["item_id"]].append(annotator)
    out = []
    for iid, who in owners.items():
        rs = [r for r in active_reviews(ctx, iid) if r.get("study_id") == study_id]
        if any(r.get("adjudication") for r in rs):
            continue
        human = [r for r in rs if not r.get("adjudication")]
        unsure = any(r["action"] == "unsure" for r in human)
        finals = {r["annotator"]: r["final_label"] for r in human if r["action"] != "unsure"}
        differ = len(who) >= 2 and len(finals) >= 2 and len(set(finals.values())) > 1
        if unsure or differ:
            labels = sorted(set(str(v) for v in finals.values()))
            out.append({"item_id": iid, "labels": (["unsure"] if unsure else []) + labels, "reason": "unsure" if unsure else "disagreement"})
    return out


def adjudicate(ctx: Any, specs: dict[str, LabelTaskSpec], study_id: str, adjudicator: str, item_id: str,
               final_label: str) -> dict[str, Any]:
    if item_id not in {d["item_id"] for d in disagreements(ctx, study_id)}:
        raise StudyError(f"item {item_id} has no open disagreement in study {study_id}")
    task = ctx.store.get("annotation_item", item_id)["task"]
    return submit_review(ctx, specs[task], item_id, adjudicator, "edited", final_label, 0.0, "adjudication",
                         adjudication=True, study_id=study_id, screen_version=SCREEN_VERSION)


def study_rows(ctx: Any, study_id: str) -> list[dict[str, Any]]:
    """One row per active review in the study: the study table."""
    s = _study(ctx, study_id)
    gold = {g["item_id"]: g["gold_label"] for g in ctx.store.query("gold_item", limit=1_000_000)}
    rows = []
    for annotator, slots in s["assignment"].items():
        for a in slots:
            for r in _mine(ctx, a["item_id"], annotator, study_id):
                rows.append({"study_id": study_id, "item_id": r["item_id"], "task": r["task"], "condition": r["condition"],
                             "annotator": annotator, "position": a["position"], "action": r["action"],
                             "proposed_label": r["proposed_label"], "final_label": r["final_label"],
                             "seconds": r["seconds"], "idle_seconds": r.get("idle_seconds", 0.0), "replays": r["replays"],
                             "gold_label": gold.get(r["item_id"], ""), "schema_version": r["schema_version"],
                             "screen_version": r["screen_version"], "simulated": r["simulated"]})
    return sorted(rows, key=lambda x: (x["annotator"], x["position"]))


def dashboard(ctx: Any, study_id: str) -> dict[str, Any]:
    s = _study(ctx, study_id)
    rows = study_rows(ctx, study_id)
    assigned = sum(len(v) for v in s["assignment"].values())
    by_cond: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_ann: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        by_cond[r["condition"]].append(r)
        by_ann[r["annotator"]].append(r)

    def gold_acc(rs: list[dict[str, Any]]) -> Optional[float]:
        g = [r for r in rs if r["gold_label"]]
        return round(agreement([r["final_label"] for r in g], [r["gold_label"] for r in g]), 4) if g else None

    def rates(rs: list[dict[str, Any]]) -> dict[str, float]:
        c = Counter(r["action"] for r in rs)
        return {a: round(n / len(rs), 4) for a, n in c.items()} if rs else {}

    pairs: dict[str, dict[str, str]] = defaultdict(dict)
    for r in rows:
        pairs[r["item_id"]][r["annotator"]] = str(r["final_label"])
    doubled = [(list(v.values())[0], list(v.values())[1]) for v in pairs.values() if len(v) >= 2]
    tasks = s["tasks"]
    all_items = [it for it in ctx.store.query("annotation_item", limit=1_000_000) if it["task"] in tasks]
    return {
        "study_id": study_id, "assigned": assigned, "done": len(rows), "backlog": assigned - len(rows),
        "per_annotator": {a: {"done": len(rs), "of": len(s["assignment"][a]), "gold_accuracy": gold_acc(rs),
                              "median_seconds": statistics.median([r["seconds"] for r in rs]) if rs else None}
                          for a, rs in sorted(by_ann.items())},
        "per_condition": {c: {"done": len(rs), "median_seconds": statistics.median([r["seconds"] for r in rs]) if rs else None,
                              "action_rates": rates(rs), "gold_accuracy": gold_acc(rs)} for c, rs in sorted(by_cond.items())},
        "per_task": {t: {"done": sum(r["task"] == t for r in rows)} for t in tasks},
        "agreement": {"double_annotated": len(doubled),
                      "kappa": round(cohen_kappa([a for a, _ in doubled], [b for _, b in doubled]), 4) if doubled else None},
        "open_disagreements": len(disagreements(ctx, study_id)),
        "auto_accepted_share": round(sum(it["status"] == "auto_accepted" for it in all_items) / len(all_items), 4) if all_items else 0.0,
    }


EXPORT_COLUMNS = ("study_id", "item_id", "task", "condition", "annotator", "position", "action", "proposed_label",
                  "final_label", "gold_label", "seconds", "idle_seconds", "replays", "schema_version", "screen_version", "simulated")


def export_csv(ctx: Any, study_id: str, out_dir: str | Path) -> Path:
    """Write the study table to the work area. No frames, and pseudonyms only."""
    from parallax.core.footage import FootageGuard

    out = FootageGuard.for_roots().check_output(Path(out_dir))
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"{study_id}.csv"
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=EXPORT_COLUMNS, extrasaction="ignore")
        w.writeheader()
        w.writerows(study_rows(ctx, study_id))
    ctx.log.append("annotation.export", "annotation_engine", {"study_id": study_id, "file": str(path)})
    return path


def simulate_study(ctx: Any, specs: dict[str, LabelTaskSpec], study_id: str, gold: dict[str, str], error_rate: float,
                   seed: int = 0) -> int:
    """Drive the same study functions the endpoints use with simulated annotators, for tests."""
    rng = random.Random(seed)
    s = _study(ctx, study_id)
    n = 0
    for annotator in s["annotators"]:
        while True:
            item = next_item(ctx, specs, study_id, annotator)
            if item is None:
                break
            rec_id = ctx.store.get("annotation_item", item["item_id"])["record_id"]
            spec = specs[item["task"]]
            g = gold.get(rec_id, spec.label_space[0])
            ans = g if rng.random() >= error_rate else rng.choice([x for x in spec.label_space if x != g])
            proposed = ctx.store.get("proposal", f"p-{item['item_id']}")["label"]
            action = "accepted" if ans == proposed else ("rejected" if spec.is_anomaly and ans == "normal" else "edited")
            t0 = rng.uniform(0, 1000)
            times = [t0, t0 + rng.uniform(1500, 9000)]
            submit(ctx, specs, study_id, annotator, item["item_id"], action, ans if action == "edited" else None, times,
                   simulated=True)
            n += 1
    return n
