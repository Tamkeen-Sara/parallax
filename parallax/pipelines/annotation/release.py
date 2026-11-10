"""Label releases: versioned, hashed sets of final labels with a datasheet and module exports.

A release gathers the final label of every decided item of the chosen tasks (auto accepted,
reviewed or adjudicated), validates each against the label schema, and writes:

* ``labels.jsonl``: every label, each with its Event Record id and the field values it came from.
* ``exports/<module>.jsonl``: the same labels split by module, ready for training (identity
  pairs for Module 2, attribute tags and descriptions for Module 3, event clips for Module 1).
* ``datasheet.json``: schema version, tasks, counts by task, label and decision route, the data
  classes included, and the release hash.

The release id is a hash of the labels, so the same decisions always give the same id, and
``read_label_release`` refuses a release whose files no longer match its hash.
"""

from __future__ import annotations

import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable

from parallax.core.labels import SCHEMA_VERSION, validate_label
from parallax.pipelines.annotation.engine import final_label_of, label_record
from parallax.pipelines.annotation.spec import LabelTaskSpec
from parallax.pipelines.annotation.study import items_of
from parallax.pipelines.data.common import content_hash, read_json, read_jsonl, write_json, write_jsonl


class ReleaseError(RuntimeError):
    pass


def build_label_release(ctx: Any, specs: Iterable[LabelTaskSpec], out_dir: str | Path, name: str = "labels") -> dict[str, Any]:
    labels: list[dict[str, Any]] = []
    routes: Counter = Counter()
    per_task: dict[str, Counter] = defaultdict(Counter)
    data_classes: set[str] = set()
    for spec in specs:
        for item in sorted(items_of(ctx, spec.name), key=lambda r: r["item_id"]):
            final, how = final_label_of(ctx, item["item_id"])
            if final is None:
                continue
            record = ctx.store.get("event_record", item["record_id"])
            proposal = ctx.store.get("proposal", f"p-{item['item_id']}")
            if how == "auto" or final == proposal["label"]:
                produced = {**proposal["proposer"], "decided_by": how}
            else:
                produced = {"kind": "human", "name": "review", "decided_by": how}
            rec = label_record(spec, record, final, produced, (proposal.get("label_record") or {}).get("derived_from") or {})
            if rec is None:
                continue
            rec["module"] = spec.module
            rec["item_id"] = item["item_id"]
            validate_label(rec, item["item_id"])
            labels.append(rec)
            routes[how] += 1
            per_task[spec.name][final] += 1
            data_classes.add(item["data_class"])
    if not labels:
        raise ReleaseError("no decided items to release; review or auto accept some items first")
    labels.sort(key=lambda r: r["item_id"])
    release_id = "lrel-" + content_hash(labels)[:16]
    out = Path(out_dir) / release_id
    write_jsonl(out / "labels.jsonl", labels)
    by_module: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in labels:
        by_module[r["module"]].append(r)
    for module, rows in by_module.items():
        write_jsonl(out / "exports" / f"{module}.jsonl", rows)
    datasheet = {
        "release_id": release_id, "name": name, "schema_version": SCHEMA_VERSION, "created_at": time.time(),
        "labels": len(labels), "tasks": {t: dict(c) for t, c in sorted(per_task.items())}, "routes": dict(routes),
        "data_classes": sorted(data_classes), "exports": sorted(f"exports/{m}.jsonl" for m in by_module),
        "note": "Campus labels never leave the lab. Simulated reviews are tests of the pipeline, not annotation results.",
    }
    write_json(out / "datasheet.json", datasheet)
    ctx.store.put("label_release", release_id, {**datasheet, "dir": str(out)}, ts=datasheet["created_at"])
    ctx.log.append("annotation.release", "annotation_engine", {"release_id": release_id, "labels": len(labels),
                                                               "routes": dict(routes), "data_classes": sorted(data_classes)})
    return {**datasheet, "dir": str(out)}


def read_label_release(release_dir: str | Path) -> dict[str, Any]:
    """Read a release back and check that its labels still match its id."""
    d = Path(release_dir)
    sheet = read_json(d / "datasheet.json")
    if sheet is None:
        raise ReleaseError(f"{d} has no datasheet.json")
    labels = read_jsonl(d / "labels.jsonl")
    if "lrel-" + content_hash(labels)[:16] != sheet["release_id"]:
        raise ReleaseError(f"{d}: labels.jsonl does not match release id {sheet['release_id']}; the release was changed")
    for i, rec in enumerate(labels):
        validate_label(rec, f"labels.jsonl record {i}")
    return {"datasheet": sheet, "labels": labels}
