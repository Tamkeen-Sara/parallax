"""The refinement loop: classify reviewer corrections, trace each to a stage, propose fixes.

MAVEN classifies reviewer-found errors into six categories, traces each to the stage that caused
it, and decides whether it is a prompt gap (fixable by rewriting a prompt) or a system limitation
(needing a structural change, such as event centred chunks when fixed chunks cut events in half).
Parallax keeps that loop and adds two categories of its own, identity error and attribute error.

Nothing here edits a prompt or a spec. The loop writes proposed changes to a file for a person
to approve; the engine never rewrites itself unattended.
"""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Any, Optional

from parallax.pipelines.annotation.spec import LabelTaskSpec
from parallax.pipelines.data.common import write_jsonl

CATEGORIES = ("misinformation", "hallucination", "missing_information", "temporal_error", "spatial_error",
              "attribution_error", "identity_error", "attribute_error")
STAGES = ("perception", "event_record", "proposer", "judge", "spec")
KINDS = ("prompt_gap", "system_limitation")


def classify(spec: LabelTaskSpec, proposal: dict[str, Any], judgement: dict[str, Any], review: dict[str, Any],
             record: dict[str, Any]) -> Optional[dict[str, str]]:
    """Category, stage and kind of one correction, or None when the proposal was kept.

    A reviewer's own ``error_category`` wins. Otherwise the category follows from the label type
    and the direction of the change, the stage from what the record and judge show, and the kind
    from the stage: a record missing the information is a system limitation, a confident wrong
    proposal on a complete record is a prompt gap.
    """
    if review["action"] in ("accepted", "unsure"):
        return None
    proposed, final = proposal["label"], review.get("final_label")
    category = review.get("error_category")
    if category not in CATEGORIES:
        if spec.label_type == "identity_pair":
            category = "identity_error"
        elif spec.label_type == "attributes":
            category = "attribute_error"
        elif spec.is_anomaly and proposed == "normal":
            category = "missing_information"
        elif spec.is_anomaly and final == "normal":
            category = "hallucination" if not proposal.get("reason") else "misinformation"
        else:
            category = "misinformation"
    from parallax.pipelines.annotation.event_record import RecordError, get_field

    missing = []
    for path in spec.requires:
        try:
            value = get_field(record, path)
        except RecordError:
            missing.append(path)
            continue
        if value in (None, [], {}) or (isinstance(value, list) and all(v in (None, {}, []) for v in value)):
            missing.append(path)
    if missing:
        stage, kind = "event_record", "system_limitation"
    elif not record.get("tracks"):
        stage, kind = "perception", "system_limitation"
    elif judgement.get("verdict") == "accept" and proposal.get("confidence", 0) < 0.5:
        stage, kind = "judge", "prompt_gap"
    else:
        stage, kind = "proposer", "prompt_gap"
    return {"category": category, "stage": stage, "kind": kind, "missing_fields": ",".join(missing)}


def classify_reviews(ctx: Any, spec: LabelTaskSpec) -> dict[str, Any]:
    rows = []
    for review in ctx.store.query("review", limit=1_000_000, newest_first=False):
        if review["task"] != spec.name or review.get("adjudication") or review.get("undone"):
            continue
        iid = review["item_id"]
        item = ctx.store.get("annotation_item", iid)
        c = classify(spec, ctx.store.get("proposal", f"p-{iid}"), ctx.store.get("judgement", f"j-{iid}"), review,
                     ctx.store.get("event_record", item["record_id"]))
        if c:
            rows.append({"item_id": iid, "review_id": review["review_id"], **c})
    return {"rows": rows, "counts": Counter(r["category"] for r in rows)}


SUGGESTIONS = {
    ("event_record", "system_limitation"): "Add or fill the Event Record fields {fields}; the proposer cannot use what the record lacks.",
    ("perception", "system_limitation"): "Stage 1 found no tracks here; check detection on this camera before changing prompts.",
    ("proposer", "prompt_gap"): "Rewrite the proposer prompt or rule parameters for {category} errors; show the reviewer's correction as an example.",
    ("judge", "prompt_gap"): "The judge accepted low confidence proposals that were wrong; add a rule check or tighten the judge prompt.",
}


def propose_changes(ctx: Any, spec: LabelTaskSpec, out_path: str | Path, min_count: int = 2) -> list[dict[str, Any]]:
    """Group corrections by stage, kind and category and write suggested changes for a person to approve."""
    res = classify_reviews(ctx, spec)
    groups: Counter = Counter((r["stage"], r["kind"], r["category"], r["missing_fields"]) for r in res["rows"])
    out = []
    for (stage, kind, category, fields), n in groups.most_common():
        if n < min_count:
            continue
        text = SUGGESTIONS.get((stage, kind), "Review these corrections by hand.").format(fields=fields or "listed", category=category)
        out.append({"task": spec.name, "stage": stage, "kind": kind, "category": category, "count": n,
                    "suggestion": text, "status": "proposed", "approved_by": None})
    write_jsonl(out_path, out)
    ctx.log.append("annotation.refinement_proposed", "annotation_engine",
                   {"task": spec.name, "proposals": len(out), "file": str(out_path)})
    return out
