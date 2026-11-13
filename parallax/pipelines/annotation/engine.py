"""The annotation engine: Event Records in, proposals, judgements and routed review items out.

One run labels one body of footage for one label task:

1. Each Event Record is stored and becomes an ``annotation_item`` for the task.
2. The proposer reads only the record fields the spec lists and writes a ``proposal`` with a
   label, a written reason and a confidence.
3. The judge writes a ``judgement`` (rule checks, then the model judge if one is configured).
4. Routing marks the item ``auto_accepted`` or ``awaiting_review``.

Human or simulated reviews arrive through ``submit_review`` and are stored as ``review``
documents. Every step is logged to the hash-chained event log, and every label the engine
produces carries the Event Record id and the field values it was derived from.
"""

from __future__ import annotations

import hashlib
import time
from pathlib import Path
from typing import Any, Callable, Iterable, Optional

from parallax.core.labels import NORMAL, SCHEMA_VERSION, validate_label
from parallax.pipelines.annotation import rules as _rules  # noqa: F401  (registers the built-in rules)
from parallax.pipelines.annotation.backends import Backend, BackendError, check_location, make_backend, render_prompt
from parallax.pipelines.annotation.event_record import view_of
from parallax.pipelines.annotation.judge import judge
from parallax.pipelines.annotation.routing import decide
from parallax.pipelines.annotation.spec import LabelTaskSpec

ACTOR = "annotation_engine"
REVIEW_ACTIONS = ("accepted", "edited", "rejected", "unsure")
CONDITIONS = ("A", "B", "C")


class EngineError(RuntimeError):
    pass


def item_id(task: str, record_id: str) -> str:
    return f"{task}:{record_id}"


def prompt_version(spec_step: Any) -> str:
    """A short hash of the prompt file, or of the rule name and parameters."""
    if spec_step.prompt:
        try:
            text = render_prompt(spec_step, {}, [])
        except OSError:
            text = spec_step.prompt
    else:
        text = f"{spec_step.rule}|{sorted(spec_step.params.items())}"
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:12]


def measured_false_accept(ctx: Any, task: str) -> Optional[float]:
    """The latest false accept rate measured for this task's judge, from ``judge_eval`` documents."""
    rows = ctx.store.query("judge_eval", status=task, limit=1)
    if not rows or rows[0].get("wrong_proposals_ruled", 1) == 0:
        return None  # a rate measured on no wrong proposals says nothing
    return rows[0]["false_accept_rate"]


def label_record(spec: LabelTaskSpec, record: dict[str, Any], label: str, produced_by: dict[str, Any],
                 derived_from: dict[str, Any], severity: Optional[str] = None) -> Optional[dict[str, Any]]:
    """The schema label a decision stands for, or None for ``unsure``.

    Every label carries the Event Record id and the field values it was derived from.
    """
    if label == "unsure":
        return None
    refs = record["unit"]["refs"]
    common = {"schema_version": SCHEMA_VERSION, "event_record_id": record["record_id"], "produced_by": produced_by,
              "derived_from": derived_from, "task": spec.name}
    if spec.label_type == "anomaly":
        rec = {"type": "anomaly", "class": label, "source": refs[0], **common}
        if label != NORMAL:
            rec["severity"] = severity or str(spec.raw.get("default_severity", "medium"))
    elif spec.label_type == "identity_pair":
        rec = {"type": "identity_pair", "a": refs[0], "b": refs[1], "judgement": label, **common}
    elif spec.label_type == "attributes":
        rec = {"type": "attributes", "attributes": {spec.raw["attribute"]: label}, "source": refs[0], **common}
    elif spec.label_type == "description":
        rec = {"type": "description", "text": label, "source": refs[0], **common}
    else:
        raise EngineError(f"{spec.name}: the engine does not build {spec.label_type} labels; use CVAT for boxes and tracks")
    validate_label(rec, f"{spec.name} label for {record['record_id']}")
    return rec


def run_task(ctx: Any, spec: LabelTaskSpec, records: Iterable[dict[str, Any]],
             backends: Optional[dict[str, Backend]] = None,
             images: Optional[Callable[[dict[str, Any]], list[Any]]] = None) -> dict[str, Any]:
    """Propose, judge and route every record for one task. Returns counts and item ids."""
    backends = backends or {}
    proposer_backend = backends.get("proposer") or make_backend(spec.proposer)
    judge_backend = backends.get("judge") or (make_backend(spec.judge) if spec.judge else None)
    fa = measured_false_accept(ctx, spec.name)
    labels = spec.label_space if spec.label_type != "description" else []
    counts = {"items": 0, "auto_accepted": 0, "awaiting_review": 0, "skipped_existing": 0}
    ids = []
    for record in records:
        check_location(record)
        iid = item_id(spec.name, record["record_id"])
        if ctx.store.get("annotation_item", iid) is not None:
            counts["skipped_existing"] += 1
            continue
        ctx.store.put("event_record", record["record_id"], record, camera_id=record["scene"].get("camera_id"),
                      status=record["data_class"])
        view = view_of(record, spec.requires)
        imgs = images(record) if images and spec.proposer.backend in ("transformers", "openai_compatible") else None
        try:
            out = proposer_backend.run(spec.proposer, view, record, labels + (["unsure"] if labels else []),
                                       role="proposer", images=imgs, task=spec.name)
        except BackendError as e:
            # One failed model call must not end a long run. The item is left out, logged, and made on the next run.
            counts["failed"] = counts.get("failed", 0) + 1
            ctx.log.append("annotation.model_call_failed", "annotation_engine", {"task": spec.name, "record_id": record["record_id"], "reason": str(e)[:200]})
            continue
        produced_by = {"kind": "rule" if spec.proposer.backend == "rule" else "model",
                       "name": spec.proposer.rule or spec.proposer.model, "backend": spec.proposer.backend}
        proposal = {
            "proposal_id": f"p-{iid}", "item_id": iid, "task": spec.name, "label": out["label"],
            "reason": out.get("reason", ""), "confidence": float(out.get("confidence", 0.5)),
            "proposer": produced_by, "prompt_version": prompt_version(spec.proposer),
            "label_record": label_record(spec, record, out["label"], produced_by, view),
        }
        judgement = judge(spec, proposal, record, judge_backend)
        judgement.update({"judgement_id": f"j-{iid}", "item_id": iid, "proposal_id": proposal["proposal_id"]})
        route = decide(spec, proposal, judgement, fa)
        status = "auto_accepted" if route["route"] == "auto_accepted" else "awaiting_review"
        item = {"item_id": iid, "task": spec.name, "module": spec.module, "unit": record["unit"],
                "record_id": record["record_id"], "schema_version": SCHEMA_VERSION, "data_class": record["data_class"],
                "dataset": record.get("dataset", ""), "view": spec.view, "status": status, "route_reason": route["why"],
                "created_at": time.time()}
        now = time.time()
        ctx.store.put("proposal", proposal["proposal_id"], proposal, ts=now, status=spec.name)
        ctx.store.put("judgement", judgement["judgement_id"], judgement, ts=now, status=spec.name)
        ctx.store.put("annotation_item", iid, item, camera_id=record["scene"].get("camera_id"), ts=now, status=status)
        ctx.log.append("annotation.item", ACTOR, {
            "item_id": iid, "task": spec.name, "record_id": record["record_id"], "proposal": proposal["label"],
            "proposal_confidence": proposal["confidence"], "judge": judgement["verdict"],
            "rules_failed": [f["rule"] for f in judgement["rules_failed"]], "route": status})
        counts["items"] += 1
        counts[status] += 1
        ids.append(iid)
    ctx.log.append("annotation.run", ACTOR, {"task": spec.name, "counts": counts, "measured_false_accept": fa})
    return {"task": spec.name, "counts": counts, "item_ids": ids}


def submit_review(ctx: Any, spec: LabelTaskSpec, iid: str, annotator: str, action: str,
                  final_label: Optional[str] = None, seconds: float = 0.0, condition: str = "B",
                  replays: int = 0, error_category: Optional[str] = None, note: str = "",
                  simulated: bool = False, screen_version: str = "api", adjudication: bool = False,
                  study_id: Optional[str] = None, idle_seconds: float = 0.0) -> dict[str, Any]:
    """Record one review of an item and update the item's status.

    ``accepted`` keeps the proposed label, ``edited`` replaces it with ``final_label``,
    ``rejected`` means the proposal is wrong (for anomaly tasks, that the range is normal) and
    ``unsure`` sends the item to an adjudicator. An adjudicator's review (``adjudication=True``)
    settles disagreements and becomes the gold label for the agreement figures.
    """
    if action not in REVIEW_ACTIONS:
        raise EngineError(f"action must be one of {REVIEW_ACTIONS}")
    if condition not in CONDITIONS and not (adjudication and condition == "adjudication"):
        raise EngineError(f"condition must be one of {CONDITIONS}")
    if not annotator.strip():
        raise EngineError("an annotator pseudonym is required")
    item = ctx.store.get("annotation_item", iid)
    if item is None:
        raise EngineError(f"unknown item {iid}")
    proposal = ctx.store.get("proposal", f"p-{iid}")
    if action == "accepted":
        final = proposal["label"]
    elif action == "edited":
        allowed = spec.label_space if spec.label_type != "description" else None
        if not final_label or (allowed is not None and final_label not in allowed):
            raise EngineError(f"an edit needs a final label from {allowed}")
        final = final_label
    elif action == "rejected":
        final = NORMAL if spec.is_anomaly else None
    else:
        final = None
    n = len(ctx.store.query("review", status=iid, limit=10_000))
    review = {"review_id": f"r-{iid}-{n + 1}", "item_id": iid, "task": spec.name, "annotator": annotator,
              "action": action, "proposed_label": proposal["label"], "final_label": final, "seconds": round(seconds, 2),
              "replays": replays, "condition": condition, "error_category": error_category, "note": note,
              "schema_version": SCHEMA_VERSION, "screen_version": screen_version, "simulated": simulated,
              "adjudication": adjudication, "study_id": study_id, "idle_seconds": round(idle_seconds, 2),
              "undone": False, "ts": time.time()}
    ctx.store.put("review", review["review_id"], review, ts=review["ts"], status=iid)
    item["status"] = {"unsure": "needs_adjudication"}.get(action, "reviewed")
    ctx.store.put("annotation_item", iid, item, camera_id=(item.get("unit") or {}).get("camera_id"), ts=item["created_at"],
                  status=item["status"])
    ctx.log.append("annotation.review", ACTOR, {k: review[k] for k in (
        "review_id", "item_id", "task", "annotator", "action", "final_label", "seconds", "condition", "simulated")})
    return review


def final_label_of(ctx: Any, iid: str) -> tuple[Optional[str], str]:
    """The label an item ends with and how it got there: auto, review, adjudication or pending."""
    item = ctx.store.get("annotation_item", iid)
    if item is None:
        raise EngineError(f"unknown item {iid}")
    if item["status"] == "auto_accepted":
        return ctx.store.get("proposal", f"p-{iid}")["label"], "auto"
    reviews = active_reviews(ctx, iid)
    adjudicated = [r for r in reviews if r.get("adjudication")]
    if adjudicated:
        return adjudicated[-1]["final_label"], "adjudication"
    decided = [r for r in reviews if r["action"] != "unsure"]
    if decided:
        return decided[-1]["final_label"], "review"
    return None, "pending"


def active_reviews(ctx: Any, iid: str) -> list[dict[str, Any]]:
    """An item's reviews in time order, without the ones their author undid."""
    return sorted((r for r in ctx.store.query("review", status=iid, limit=10_000) if not r.get("undone")),
                  key=lambda r: r["ts"])


def load_records(path: str | Path) -> list[dict[str, Any]]:
    from parallax.pipelines.data.common import read_jsonl

    return read_jsonl(path)
