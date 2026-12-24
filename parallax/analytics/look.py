"""What a person looks like and is doing, in the words of the campus ground truth.

The live camera page shows this when an operator hovers over a box. It replaces the model internals
(crop quality, face counts, match scores) that the hover used to show with the fields an annotator
fills in on the ground truth sheets: upper and lower garment with their colours, outer layer, head
and face covering, carried items, and the latest posture and activity.

Two sources feed it, and the answer says which gave each field:

* the behaviour labeller (Qwen3-VL-2B on the lab machine), which names attire directly in the
  ground truth vocabulary, including garments a Western attribute model has no word for (kameez,
  shalwar, dupatta, hijab), together with posture, activity and objects;
* the live tracklet itself, which always has colours from the appearance terms and a PA-100K
  attribute vector, mapped onto the nearest ground truth word where one exists.

The labeller's answer wins where both exist, because it uses the ground truth's own words. Nothing
here infers emotion or intent; activity is only what the camera saw the person doing.
"""
from __future__ import annotations

import json
from typing import Any, Optional

from parallax.analytics import campus

# How far back a behaviour record still describes the person now.
BEHAVIOUR_REACH_S = 900.0
# How many of the newest tracklets are searched for one carrying attributes.
RECENT_TRACKLETS = 20
# A colour from the appearance terms is named only when it covers at least this share of the region.
COLOUR_SHARE = 0.3

# PA-100K attributes and the ground truth field and value each one stands for.
PA100K_TO_GT = {
    "Trousers": ("lower_type", "trousers"),
    "Shorts": ("lower_type", "shorts"),
    "Skirt&Dress": ("lower_type", "skirt"),
    "LongCoat": ("outer_layer", "coat"),
    "Hat": ("head_covering", "cap"),
}
PA100K_CARRIED = {"Backpack": "backpack", "HandBag": "handbag", "ShoulderBag": "bag"}


def _thresholds(ctx: Any) -> dict[str, float]:
    """Per attribute thresholds of the promoted search attributes bundle, or none."""
    try:
        d = ctx.bundle_dir("search", "attributes")
    except Exception:
        return {}
    if d is None or not (d / "calibration.json").exists():
        return {}
    return {k: float(v) for k, v in (json.loads((d / "calibration.json").read_text()).get("thresholds") or {}).items()}


def _from_tracklet(t: dict[str, Any], thresholds: dict[str, float]) -> tuple[dict[str, str], list[str]]:
    attrs = t.get("attributes") or {}
    out: dict[str, str] = {}
    terms = attrs.get("appearance_terms") or {}
    for region, key in (("upper", "upper_colour"), ("lower", "lower_colour")):
        top = (terms.get(region) or [None])[0]
        if top and top[1] >= COLOUR_SHARE and top[0] in campus.ATTIRE_VOCAB[key]:
            out[key] = top[0]
    ped = attrs.get("pedestrian") or {}
    for name, (key, value) in PA100K_TO_GT.items():
        if ped.get(name, 0.0) >= thresholds.get(name, 0.5) and key not in out:
            out[key] = value
    carried = [word for name, word in PA100K_CARRIED.items() if ped.get(name, 0.0) >= thresholds.get(name, 0.5)]
    return out, carried


def person_look(ctx: Any, global_id: str) -> dict[str, Any]:
    """The ground truth style description of one person, from their newest records."""
    recent = ctx.store.query("tracklet", global_id=global_id, limit=RECENT_TRACKLETS, newest_first=True)
    latest = recent[0] if recent else None
    with_attrs = next((t for t in recent if (t.get("attributes") or {}).get("pedestrian") or (t.get("attributes") or {}).get("appearance_terms")), None)
    attire: dict[str, dict[str, str]] = {}
    carried: list[str] = []
    if with_attrs:
        fields, carried = _from_tracklet(with_attrs, _thresholds(ctx))
        attire = {k: {"value": v, "source": "attribute model"} for k, v in fields.items()}
    behaviour = None
    if latest:
        rows = ctx.store.query("behaviour", global_id=global_id, ts_from=latest["end_ts"] - BEHAVIOUR_REACH_S, ts_to=latest["end_ts"] + 60,
                               limit=1, newest_first=True)
        behaviour = rows[0] if rows else None
    if behaviour:
        for k, v in (behaviour.get("attire") or {}).items():
            if v != "cannot_see":
                attire[k] = {"value": v, "source": "behaviour labeller"}
        carried = sorted(set(carried) | set(behaviour.get("objects") or []))
    return {
        "global_id": global_id,
        "seen_at": latest["end_ts"] if latest else None,
        "camera_id": latest["camera_id"] if latest else None,
        "attire": {k: attire[k] for k in campus.ATTIRE_VOCAB if k in attire},
        "carried": carried,
        "behaviour": None if not behaviour else {
            "ts": behaviour["ts"], "role": behaviour["role"], "posture": behaviour["posture"], "activity": behaviour["activity"],
            "teacher_activity": behaviour["teacher_activity"], "producer": behaviour.get("producer"),
        },
        "pedestrian_model": ((with_attrs or {}).get("attributes") or {}).get("pedestrian_model"),
    }


def phone_share(ctx: Any, global_id: str, ts_from: Optional[float], ts_to: Optional[float]) -> Optional[float]:
    """Share of a person's behaviour samples in a range in which a phone was in use."""
    rows = ctx.store.query("behaviour", global_id=global_id, ts_from=ts_from, ts_to=ts_to, limit=5000)
    return sum(r["activity"] == "using_phone" for r in rows) / len(rows) if rows else None
