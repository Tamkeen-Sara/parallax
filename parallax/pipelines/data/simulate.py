"""The simulated annotator: answers the review queue from ground truth, with a set error rate.

It lets the whole annotation measurement path (decisions, release, agreement, kappa, accepted,
edited and rejected counts, timing columns) run without any person, which is how the
measurement code is tested before the study starts. Its numbers describe the simulator, not
people, and are never reported as annotation results.

Ground truth is a label file in the schema of ``parallax.core.labels``: ``anomaly`` records whose
``source`` names the ``clip_id`` and a frame range in the same numbering as the proposals. A
proposal's gold label is the class of the truth range on the same clip that overlaps it most,
or ``normal`` when none overlaps enough.

The annotator model is simple and stated openly. With probability ``1 - error_rate`` the answer
is the gold label. Otherwise it is one of the other labels, chosen uniformly. The answer then
becomes an action on the proposal: the proposed class kept is ``accepted``, ``normal`` is
``rejected``, and any other class is ``edited`` to that class. Seconds per item are drawn from a
log-normal distribution per action, so the timing columns are exercised; they are placeholders,
not estimates of human speed.
"""

from __future__ import annotations

import math
import random
from pathlib import Path
from typing import Any

from parallax.core.labels import ANOMALY_CLASSES, NORMAL, SCHEMA_VERSION, read_label_file, validate_label
from parallax.pipelines.data.annotate import apply_review, load_review
from parallax.pipelines.data.common import write_jsonl
from parallax.pipelines.data.measure import STUDY_COLUMNS, summarise_review

LABEL_SPACE: tuple[str, ...] = (*sorted(ANOMALY_CLASSES), NORMAL)
# Median seconds per action for the placeholder timing model.
MEDIAN_SECONDS = {"accepted": 4.0, "rejected": 5.0, "edited": 12.0}


def _overlap(a0: int, a1: int, b0: int, b1: int) -> int:
    return max(0, min(a1, b1) - max(a0, b0) + 1)


def gold_label(proposal: dict[str, Any], truths: list[dict[str, Any]], min_overlap: float = 0.3) -> str:
    """The truth class of the range that overlaps the proposal most, or ``normal``."""
    p0, p1 = int(proposal["frame_start"]), int(proposal["frame_end"])
    best, best_frac = NORMAL, 0.0
    for t in truths:
        src = t["source"]
        if src.get("clip_id") != proposal["clip_id"]:
            continue
        frac = _overlap(p0, p1, int(src["start_frame"]), int(src["end_frame"])) / max(1, p1 - p0 + 1)
        if frac >= min_overlap and frac > best_frac:
            best, best_frac = t["class"], frac
    return best


def load_truth(path: str | Path) -> list[dict[str, Any]]:
    """Read and validate a truth label file; only clip-anchored anomaly records are used."""
    rows = read_label_file(path)
    out = []
    for i, r in enumerate(rows):
        validate_label(r, f"truth record {i}")
        src = r.get("source") or {}
        if r["type"] == "anomaly" and src.get("clip_id") and src.get("start_frame") is not None:
            out.append(r)
    return out


class SimulatedAnnotator:
    def __init__(self, error_rate: float, seed: int = 0, name: str = "sim-annotator"):
        if not 0.0 <= error_rate <= 1.0:
            raise ValueError("error_rate must be between 0 and 1")
        self.error_rate = error_rate
        self.rng = random.Random(seed)
        self.name = name

    def answer(self, gold: str) -> str:
        if self.rng.random() < self.error_rate:
            return self.rng.choice([lab for lab in LABEL_SPACE if lab != gold])
        return gold

    @staticmethod
    def action(proposed: str, answer: str) -> str:
        if answer == proposed:
            return "accepted"
        return "rejected" if answer == NORMAL else "edited"

    def seconds(self, action: str) -> float:
        return round(self.rng.lognormvariate(math.log(MEDIAN_SECONDS[action]), 0.4), 2)


def simulate_review(release_dir: str | Path, truths: list[dict[str, Any]], error_rate: float, seed: int = 0,
                    reviewer: str = "sim-annotator", write: bool = True, ctx: Any = None,
                    task: str = "anomaly_event", min_overlap: float = 0.3) -> dict[str, Any]:
    """Answer every pending proposal of a release and return the study rows and measurements.

    With ``write`` the decisions go through ``apply_review`` like a person's, each marked
    ``simulated``, and the study rows are written to
    ``annotations/simulated_review_<reviewer>.jsonl``.
    """
    release_dir = Path(release_dir)
    pending = [p for p in load_review(release_dir) if p.get("status", "proposed") == "proposed"]
    ann = SimulatedAnnotator(error_rate, seed, reviewer)
    rows: list[dict[str, Any]] = []
    accept: list[str] = []
    reject: list[str] = []
    edit: dict[str, str] = {}
    extra: dict[str, dict[str, Any]] = {}
    for p in sorted(pending, key=lambda x: x["proposal_id"]):
        gold = gold_label(p, truths, min_overlap)
        ans = ann.answer(gold)
        act = ann.action(p["kind"], ans)
        secs = ann.seconds(act)
        rows.append(dict(zip(STUDY_COLUMNS, (
            p["proposal_id"], task, "B", reviewer, p["kind"], ans, gold, act, secs, 0, int(act == "edited"),
            SCHEMA_VERSION, "simulated", True))))
        {"accepted": accept, "rejected": reject}.get(act, []).append(p["proposal_id"])
        if act == "edited":
            edit[p["proposal_id"]] = ans
        extra[p["proposal_id"]] = {"seconds": secs, "simulated": True, "error_rate": error_rate}
    metrics = summarise_review(rows, LABEL_SPACE) if rows else {"items": 0}
    metrics.update({"error_rate": error_rate, "seed": seed, "reviewer": reviewer})
    if write and rows:
        apply_review(release_dir, accept=accept, reject=reject, edit=edit, reviewer=reviewer,
                     note=f"simulated annotator, error rate {error_rate}", extra=extra)
        write_jsonl(release_dir / "annotations" / f"simulated_review_{reviewer}.jsonl", rows)
    if ctx is not None:
        ctx.log.append("annotation.simulated_review", "data_pipeline", {
            "release_dir": str(release_dir), "reviewer": reviewer, "error_rate": error_rate, "seed": seed,
            "items": metrics.get("items", 0), "actions": metrics.get("actions"), "written": bool(write and rows)})
    return {"rows": rows, "metrics": metrics}
