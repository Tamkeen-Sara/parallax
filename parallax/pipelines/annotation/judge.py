"""The judge: rule checks on the Event Record plus an optional model judge.

The judge reads the proposal, its written reason and the Event Record, and returns ``accept``,
``reject`` or ``unsure`` with its own reason. Rule checks catch errors a language model misses
and cost nothing: a proposal that breaks one is rejected whatever a model says. A model judge,
when the spec names one, should come from a different model family than the proposer, so the two
make less correlated mistakes. A label may be auto accepted only when both agree and the task's
measured false accept rate is below its threshold (``routing.decide``).
"""

from __future__ import annotations

from typing import Any, Callable, Optional

from parallax.pipelines.annotation.backends import Backend
from parallax.pipelines.annotation.event_record import view_of
from parallax.pipelines.annotation.spec import LabelTaskSpec

VERDICTS = ("accept", "reject", "unsure")
ABSTAIN = ("unsure", "cannot_tell")


def independent_mode(spec: LabelTaskSpec) -> bool:
    """True when the model judge answers the task itself instead of grading the proposal.

    In this mode the judge never sees the proposal: it answers the same question (for example
    same, different or cannot tell) from the evidence, and code compares the two answers. The
    first identity pair run showed why: asked to accept or reject a "different" proposal, the
    model rejected correct ones, answering "not the same person" instead of "the proposal is
    wrong". Asking the task question directly removes that confusion and also keeps the judge
    from anchoring on the proposal.
    """
    return bool(spec.judge and spec.judge.params.get("mode") == "independent")


def verdict_from_answer(answer: str, proposed: str) -> str:
    if answer in ABSTAIN:
        return "unsure"
    return "accept" if answer == proposed else "reject"

CheckFn = Callable[[dict[str, Any], dict[str, Any], dict[str, Any]], Optional[str]]
CHECKS: dict[str, CheckFn] = {}


def check(name: str) -> Callable[[CheckFn], CheckFn]:
    def deco(fn: CheckFn) -> CheckFn:
        CHECKS[name] = fn
        return fn
    return deco


@check("track_geometry")
def track_geometry(proposal, record, params) -> Optional[str]:
    """Every track must have at least two boxes of a plausible person height."""
    min_h = float(params.get("min_box_h", 20.0))
    for t in record.get("tracks") or []:
        if t["n_boxes"] < 2:
            return f"track {t['tracklet_id']} has only {t['n_boxes']} box"
        if t.get("mean_box_h") is not None and t["mean_box_h"] < min_h:
            return f"track {t['tracklet_id']} is {t['mean_box_h']:.0f} px tall, below {min_h:.0f} px"
    return None


@check("time_order")
def time_order(proposal, record, params) -> Optional[str]:
    for t in record.get("tracks") or []:
        if t["end_s"] < t["start_s"]:
            return f"track {t['tracklet_id']} ends before it starts"
    return None


@check("co_occurrence")
def co_occurrence(proposal, record, params) -> Optional[str]:
    """Cameras do not overlap, so one person cannot be on two cameras at the same moment."""
    pair = record.get("pair") or {}
    if proposal["label"] == "same" and pair.get("co_occurring") and not pair.get("same_camera"):
        return f"the two tracklets were seen at the same time ({pair.get('overlap_s')} s) on different cameras"
    return None


@check("camera_plausibility")
def camera_plausibility(proposal, record, params) -> Optional[str]:
    """Moving between two cameras takes time; a faster move rules a match out."""
    pair = record.get("pair") or {}
    min_transit = float(params.get("min_transit_s", 0.0))
    if proposal["label"] == "same" and not pair.get("same_camera") and pair.get("gap_s", 1e9) < min_transit:
        return f"a gap of {pair.get('gap_s')} s between cameras is shorter than the {min_transit:.0f} s needed to walk between them"
    return None


@check("motion_supports_class")
def motion_supports_class(proposal, record, params) -> Optional[str]:
    """A running label needs fast motion and a loitering label a long stay, by the record's own numbers."""
    tracks = record.get("tracks") or []
    if proposal["label"] == "running" and max((t["median_speed_px_s"] or 0 for t in tracks), default=0) < float(params.get("min_running_speed", 100.0)):
        return "no track in the record moves fast enough to be running"
    if proposal["label"] == "loitering" and max((t["duration_s"] for t in tracks), default=0) < float(params.get("min_loiter_s", 10.0)):
        return "no track in the record stays long enough to be loitering"
    return None


def judge(spec: LabelTaskSpec, proposal: dict[str, Any], record: dict[str, Any],
          backend: Optional[Backend] = None) -> dict[str, Any]:
    """Return the judgement for one proposal: verdict, reason, the checks run and their outcomes."""
    params = (spec.raw.get("judge") or {}).get("params") or {}
    failed = []
    for name in spec.judge_rules:
        if name not in CHECKS:
            raise ValueError(f"{spec.name}: unknown judge rule {name!r}; known rules are {sorted(CHECKS)}")
        why = CHECKS[name](proposal, record, params)
        if why:
            failed.append({"rule": name, "reason": why})
    rule_part = {"rules_run": list(spec.judge_rules), "rules_failed": failed}
    if failed:
        return {"verdict": "reject", "reason": "; ".join(f["reason"] for f in failed), "confidence": 1.0,
                "judge": "rules", **rule_part}
    if proposal["label"] == "unsure":
        return {"verdict": "unsure", "reason": "the proposer did not commit to a label", "confidence": 0.0,
                "judge": "rules", **rule_part}
    if spec.judge is None or backend is None:
        return {"verdict": "accept" if spec.judge_rules else "unsure",
                "reason": "every rule check passed" if spec.judge_rules else "no judge is configured",
                "confidence": 0.5 if spec.judge_rules else 0.0, "judge": "rules", **rule_part}
    name = f"{spec.judge.backend}:{spec.judge.model or spec.judge.rule}"
    if independent_mode(spec):
        out = backend.run(spec.judge, view_of(record, spec.requires), record, [*spec.label_space, "unsure"], role="judge",
                          task=spec.name)
        answer = out.get("label", out.get("verdict", "unsure"))
        return {"verdict": verdict_from_answer(answer, proposal["label"]), "judge_answer": answer,
                "reason": out.get("reason", ""), "confidence": float(out.get("confidence", 0.5)), "judge": name, **rule_part}
    view = {**view_of(record, spec.requires), "proposal.label": proposal["label"], "proposal.reason": proposal["reason"]}
    out = backend.run(spec.judge, view, record, list(VERDICTS), role="judge", task=spec.name)
    return {"verdict": out["verdict"], "reason": out.get("reason", ""), "confidence": float(out.get("confidence", 0.5)),
            "judge": name, **rule_part}
