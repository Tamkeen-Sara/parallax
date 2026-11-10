"""The Event Record: one description of a unit at three levels, from which every label is derived.

The design follows MAVEN (arXiv 2605.21917), which consolidates a global caption, a dense
caption and chunk captions into one intermediate record and then generates every task from
that record only, never from the raw video. Here the three levels are:

* ``scene``: camera, site, hour and weekday, and the camera's baseline (what is usual there),
  taken from the camera profile.
* ``tracks`` and ``objects``: per tracklet geometry, motion, pose summary and attributes, from
  stage 1 perception (detector, tracker, pose); for a pair of tracklets, ``pair`` adds their
  appearance similarity, time gap and whether they were seen at the same time.
* ``chunks``: short descriptions of 5 to 30 second pieces of the clip, from a local vision
  language model, or empty when none is available.

Proposers read only the fields their task spec lists in ``requires``. Every label carries the
``record_id`` of the record it came from, so it can be traced and audited.
"""

from __future__ import annotations

import datetime as dt
import math
from typing import Any, Iterable, Optional

from parallax.core.labels import SCHEMA_VERSION
from parallax.pipelines.data.common import content_hash

DATA_CLASSES = ("public", "campus")


class RecordError(ValueError):
    pass


def track_summary(tracklet_id: str, camera_id: str, boxes: list[tuple[float, float, float, float, float]],
                  fps: float, attributes: Optional[dict[str, Any]] = None, pose: Optional[dict[str, Any]] = None) -> dict[str, Any]:
    """Summarise one track from rows of ``(t_seconds, x1, y1, x2, y2)``."""
    if not boxes:
        raise RecordError(f"track {tracklet_id} has no boxes")
    rows = sorted(boxes)
    cx = [(r[1] + r[3]) / 2 for r in rows]
    cy = [(r[2] + r[4]) / 2 for r in rows]
    heights = [r[4] - r[2] for r in rows]
    speeds = []
    path = 0.0
    for i in range(1, len(rows)):
        d = math.hypot(cx[i] - cx[i - 1], cy[i] - cy[i - 1])
        path += d
        dt_s = rows[i][0] - rows[i - 1][0]
        if dt_s > 0:
            speeds.append(d / dt_s)
    speeds.sort()
    return {
        "tracklet_id": tracklet_id,
        "camera_id": camera_id,
        "start_s": round(rows[0][0], 3),
        "end_s": round(rows[-1][0], 3),
        "duration_s": round(rows[-1][0] - rows[0][0], 3),
        "n_boxes": len(rows),
        "mean_box_h": round(sum(heights) / len(heights), 1),
        "median_speed_px_s": round(speeds[len(speeds) // 2], 1) if speeds else 0.0,
        "path_len_px": round(path, 1),
        "displacement_px": round(math.hypot(cx[-1] - cx[0], cy[-1] - cy[0]), 1),
        "attributes": dict(attributes or {}),
        "pose": pose,
        "fps": fps,
    }


def scene_summary(camera_id: str, site: str, start_time: Optional[str], profile: Optional[dict[str, Any]] = None) -> dict[str, Any]:
    """Scene level: where and when, and what is usual for this camera."""
    hour = weekday = None
    if start_time:
        t = dt.datetime.fromisoformat(start_time)
        hour, weekday = t.hour, t.strftime("%A")
    profile = profile or {}
    return {"camera_id": camera_id, "site": site, "start_time": start_time, "hour": hour, "weekday": weekday,
            "location": profile.get("location", ""), "baseline": dict(profile.get("baseline") or {})}


def build_record(unit_kind: str, refs: list[dict[str, Any]], scene: dict[str, Any], tracks: list[dict[str, Any]],
                 data_class: str, dataset: str, objects: Iterable[dict[str, Any]] = (),
                 chunks: Iterable[dict[str, Any]] = (), pair: Optional[dict[str, Any]] = None,
                 built_by: Optional[dict[str, Any]] = None) -> dict[str, Any]:
    """Assemble a record. Its id is a hash of its content, so the same evidence gives the same id."""
    if unit_kind not in ("clip", "tracklet", "tracklet_pair"):
        raise RecordError(f"unit kind {unit_kind!r} must be clip, tracklet or tracklet_pair")
    if data_class not in DATA_CLASSES:
        raise RecordError(f"data_class must be one of {DATA_CLASSES}")
    if unit_kind == "tracklet_pair" and (len(tracks) != 2 or pair is None):
        raise RecordError("a tracklet pair record needs exactly two tracks and a pair section")
    body = {
        "schema_version": SCHEMA_VERSION,
        "unit": {"kind": unit_kind, "refs": refs},
        "data_class": data_class,
        "dataset": dataset,
        "scene": scene,
        "tracks": tracks,
        "objects": list(objects),
        "chunks": list(chunks),
        "pair": pair,
        "built_by": built_by or {},
    }
    return {"record_id": "er-" + content_hash(body)[:16], **body}


def pair_section(a: dict[str, Any], b: dict[str, Any], similarity: Optional[float],
                 a_abs_start: float, b_abs_start: float) -> dict[str, Any]:
    """Pair level: appearance similarity, gap in seconds, and whether the two were seen at once.

    ``*_abs_start`` are absolute (corrected) start times in seconds, so tracks from different
    clips and days can be compared.
    """
    a0, a1 = a_abs_start, a_abs_start + a["duration_s"]
    b0, b1 = b_abs_start, b_abs_start + b["duration_s"]
    overlap = max(0.0, min(a1, b1) - max(a0, b0))
    gap = 0.0 if overlap > 0 else (b0 - a1 if b0 >= a1 else a0 - b1)
    return {"similarity": None if similarity is None else round(float(similarity), 4), "gap_s": round(gap, 2),
            "same_camera": a["camera_id"] == b["camera_id"], "co_occurring": overlap > 0,
            "overlap_s": round(overlap, 2)}


def get_field(record: dict[str, Any], path: str) -> Any:
    """Read a dotted path such as ``pair.similarity`` or ``tracks[].median_speed_px_s``.

    ``name[]`` maps over a list, so ``tracks[].duration_s`` returns one value per track.
    """
    def walk(node: Any, parts: list[str]) -> Any:
        if not parts:
            return node
        head, rest = parts[0], parts[1:]
        if head.endswith("[]"):
            items = (node or {}).get(head[:-2]) or []
            return [walk(it, rest) for it in items]
        if not isinstance(node, dict) or head not in node:
            raise RecordError(f"field {path!r} is not in the Event Record")
        return walk(node[head], rest)

    return walk(record, path.split("."))


def view_of(record: dict[str, Any], requires: list[str]) -> dict[str, Any]:
    """The part of a record a proposer may read: only the fields its spec lists."""
    return {path: get_field(record, path) for path in requires}
