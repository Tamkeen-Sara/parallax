"""Domain adaptation: from a few example labels, work out what the Event Record must capture.

MAVEN adapts its pipeline by backward inference: from example target questions it derives what
the intermediate record must contain, then rewrites the prompts. Here the input is a task spec
and 10 to 20 labelled examples (Event Records with gold labels). Every leaf field of the records
is scored by how well it separates the labels (the share of its variance explained by the label,
eta squared, for numbers; the same on one-hot values for categories). The best fields become the
suggested ``requires`` list, and a proposer prompt is drafted around them.

Everything runs locally. The output is a draft written to files for a person to review and
copy into the spec; nothing is applied automatically.
"""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Any

import yaml

from parallax.pipelines.annotation.spec import LabelTaskSpec


def leaf_fields(record: dict[str, Any]) -> dict[str, Any]:
    """Flatten a record to ``path: value``; list fields are reduced to their maximum (numbers) or first value."""
    out: dict[str, Any] = {}

    def walk(node: Any, path: str) -> None:
        if isinstance(node, dict):
            for k, v in node.items():
                walk(v, f"{path}.{k}" if path else k)
        elif isinstance(node, list) and node and isinstance(node[0], dict):
            merged: dict[str, list[Any]] = defaultdict(list)

            def collect(d: dict[str, Any], prefix: str) -> None:
                for k, v in d.items():
                    key = f"{prefix}.{k}" if prefix else k
                    if isinstance(v, dict):
                        collect(v, key)
                    elif isinstance(v, (int, float, str, bool)) or v is None:
                        merged[key].append(v)

            for it in node:
                collect(it, "")
            for k, vals in merged.items():
                nums = [v for v in vals if isinstance(v, (int, float)) and not isinstance(v, bool)]
                out[f"{path}[].{k}"] = max(nums) if nums else next((v for v in vals if v is not None), None)
        elif isinstance(node, (int, float, str, bool)) or node is None:
            out[path] = node

    walk({k: v for k, v in record.items() if k not in ("record_id", "unit", "built_by", "schema_version")}, "")
    return out


def _eta_squared(values: list[float], labels: list[str]) -> float:
    n = len(values)
    mean = sum(values) / n
    total = sum((v - mean) ** 2 for v in values)
    if total == 0:
        return 0.0
    groups: dict[str, list[float]] = defaultdict(list)
    for v, lab in zip(values, labels):
        groups[lab].append(v)
    between = sum(len(g) * (sum(g) / len(g) - mean) ** 2 for g in groups.values())
    return between / total


def rank_fields(records: list[dict[str, Any]], gold: dict[str, str]) -> list[tuple[str, float]]:
    rows = [(leaf_fields(r), gold[r["record_id"]]) for r in records if r["record_id"] in gold]
    if len(rows) < 4:
        raise ValueError("backward inference needs at least four labelled examples; the plan suggests 10 to 20")
    paths = sorted({p for f, _ in rows for p in f})
    scores = []
    for path in paths:
        vals = [f.get(path) for f, _ in rows]
        labels = [lab for _, lab in rows]
        if all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in vals):
            scores.append((path, round(_eta_squared([float(v) for v in vals], labels), 4)))
        elif all(v is not None for v in vals):
            cats = sorted({str(v) for v in vals})
            if 1 < len(cats) < len(vals):
                best = max(_eta_squared([1.0 if str(v) == c else 0.0 for v in vals], labels) for c in cats)
                scores.append((path, round(best, 4)))
    return sorted(scores, key=lambda s: -s[1])


def draft_adaptation(spec: LabelTaskSpec, records: list[dict[str, Any]], gold: dict[str, str], out_dir: str | Path,
                     top_k: int = 6, min_score: float = 0.05) -> dict[str, Any]:
    ranked = rank_fields(records, gold)
    chosen = [p for p, s in ranked if s >= min_score][:top_k]
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    prompt = (
        f"You label {spec.unit.replace('_', ' ')} units for the task {spec.name}.\n"
        "You see a structured record of what perception measured, not the video.\n"
        "The fields that best separated the example labels were: " + ", ".join(chosen) + ".\n\n"
        "Record:\n{record}\n\n"
        "Choose exactly one label from: {labels}. If the record does not support any label, answer unsure.\n"
        'Reply with one JSON object: {"label": "...", "reason": "one sentence citing the fields you used", "confidence": 0.0}\n'
    )
    (out / f"{spec.name}_proposer_draft.txt").write_text(prompt, encoding="utf-8")
    suggestion = {"task": spec.name, "requires": chosen, "field_scores": ranked[:20], "examples": len(gold),
                  "status": "draft for review; copy what you accept into the task spec"}
    (out / f"{spec.name}_adaptation.yaml").write_text(yaml.safe_dump(suggestion, sort_keys=False), encoding="utf-8")
    return suggestion
