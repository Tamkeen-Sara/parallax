"""Routing: does a proposal go to a person, or may it be accepted without one?

Anomaly labels always go to a person. Any other task goes to a person unless its spec allows
auto accept, its judge's false accept rate has been measured on public data (plan Task 1.8) and
is at or below the spec's threshold, both the rule checks and the model judge accept, and the
proposer's confidence is at least the spec's ``min_confidence``. Every decision says why.
"""

from __future__ import annotations

from typing import Any, Optional

from parallax.pipelines.annotation.spec import LabelTaskSpec


def decide(spec: LabelTaskSpec, proposal: dict[str, Any], judgement: dict[str, Any],
           measured_false_accept: Optional[float]) -> dict[str, str]:
    if spec.is_anomaly:
        return {"route": "human", "why": "anomaly labels are always decided by a person"}
    if spec.routing != "auto_accept":
        return {"route": "human", "why": "the task routes every item to a person"}
    if measured_false_accept is None:
        return {"route": "human", "why": "the judge has not been measured on public data yet"}
    if measured_false_accept > (spec.max_false_accept or 0.0):
        return {"route": "human", "why": f"the measured false accept rate {measured_false_accept:.3f} is above "
                                         f"the threshold {spec.max_false_accept:.3f}"}
    if judgement["verdict"] != "accept" or proposal["label"] == "unsure":
        return {"route": "human", "why": f"the judge said {judgement['verdict']}"}
    min_conf = float((spec.raw.get("routing") or {}).get("min_confidence", 0.0))
    if proposal["confidence"] < min_conf:
        return {"route": "human", "why": f"proposer confidence {proposal['confidence']:.2f} is below {min_conf:.2f}"}
    return {"route": "auto_accepted", "why": f"judge accepted and the measured false accept rate "
                                             f"{measured_false_accept:.3f} is within {spec.max_false_accept:.3f}"}
