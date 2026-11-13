"""Rule proposers: transparent baselines that read only the Event Record.

They give every label task a proposer that runs anywhere, and they are the baseline a model
proposer must beat. Each rule receives the record view (only the fields its spec requires), the
spec parameters and the allowed labels, and returns a label, a written reason and a confidence.
"""

from __future__ import annotations

from typing import Any

from parallax.core.labels import NORMAL
from parallax.pipelines.annotation.backends import rule


def _clip(x: float) -> float:
    return max(0.0, min(1.0, x))


@rule("identity_pair_by_similarity")
def identity_pair_by_similarity(view: dict[str, Any], params: dict[str, Any], labels: list[str]) -> dict[str, Any]:
    """Same person when appearance similarity is high, different when low, cannot tell between.

    The thresholds are Module 2's calibrated accept and reject values, so this proposer is the
    re-identification model's own opinion put into words.
    """
    sim = view.get("pair.similarity")
    hi, lo = float(params.get("accept", 0.72)), float(params.get("reject", 0.55))
    if sim is None:
        return {"label": "cannot_tell", "reason": "no appearance similarity is available for this pair", "confidence": 0.0}
    if sim >= hi:
        return {"label": "same", "reason": f"appearance similarity {sim:.2f} is at or above the accept threshold {hi:.2f}",
                "confidence": _clip(0.5 + (sim - hi) / max(1e-6, 1 - hi) / 2)}
    if sim <= lo:
        return {"label": "different", "reason": f"appearance similarity {sim:.2f} is at or below the reject threshold {lo:.2f}",
                "confidence": _clip(0.5 + (lo - sim) / max(1e-6, lo) / 2)}
    return {"label": "cannot_tell", "reason": f"appearance similarity {sim:.2f} lies between {lo:.2f} and {hi:.2f}",
            "confidence": 0.3}


@rule("anomaly_from_motion")
def anomaly_from_motion(view: dict[str, Any], params: dict[str, Any], labels: list[str]) -> dict[str, Any]:
    """Running or loitering from track speed and dwell, judged against the camera's baseline.

    Both classes are scene dependent, so a camera profile may set its own ``fast_speed_px_s`` and
    ``loiter_seconds`` in ``scene.baseline``; the spec parameters are the fallback.
    """
    base = view.get("scene.baseline") or {}
    fast = float(base.get("fast_speed_px_s", params.get("fast_speed_px_s", 250.0)))
    loiter = float(base.get("loiter_seconds", params.get("loiter_seconds", 20.0)))
    speeds = view.get("tracks[].median_speed_px_s") or []
    durations = view.get("tracks[].duration_s") or []
    if "running" in labels and speeds and max(speeds) >= fast:
        s = max(speeds)
        return {"label": "running", "reason": f"a track moved at a median {s:.0f} px/s, at or above this camera's {fast:.0f} px/s",
                "confidence": _clip(0.5 + (s - fast) / fast)}
    # A loiter limit of zero switches the class off for this camera: in a classroom people are meant to sit.
    if "loitering" in labels and loiter > 0 and durations and max(durations) >= loiter:
        d = max(durations)
        return {"label": "loitering", "reason": f"a track stayed {d:.0f} s, at or above this camera's {loiter:.0f} s",
                "confidence": _clip(0.5 + (d - loiter) / loiter)}
    return {"label": NORMAL, "reason": "no track was faster or stayed longer than this camera's usual limits", "confidence": 0.6}


@rule("attribute_from_record")
def attribute_from_record(view: dict[str, Any], params: dict[str, Any], labels: list[str]) -> dict[str, Any]:
    """Copy an attribute that stage 1 already measured, such as a colour from the foreground mask."""
    attr = params["attribute"]
    values = [a.get(attr) for a in view.get("tracks[].attributes") or [] if isinstance(a, dict)]
    values = [v for v in values if v is not None]
    if values and values[0] in labels:
        return {"label": values[0], "reason": f"stage 1 measured {attr} as {values[0]}", "confidence": 0.6}
    return {"label": "unsure", "reason": f"the Event Record has no {attr} value", "confidence": 0.0}


@rule("keep_unknown")
def keep_unknown(view: dict[str, Any], params: dict[str, Any], labels: list[str]) -> dict[str, Any]:
    """Keep the unknown kind open-set discovery assigned, for a person to name or reject."""
    return {"label": "unknown", "reason": "open-set discovery placed this clip in a cluster of unnamed events",
            "confidence": 0.5}
