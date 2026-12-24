"""One person, one row: grouping search results that are the same person.

Search ranks tracklets. Module 2 gives most of them a person id, and tracklets with the same id
become one row with the others listed under it. In a classroom many tracklets stay unidentified
(too short, or ambiguous between two lookalikes), and each used to become its own row, so a single
seated student could fill half the results. An unidentified tracklet is now put under a row when
it was seen on the same camera as one of that row's tracklets, close in time
(``search.group_window_s``), and looks almost the same (appearance cosine at least the grouping
similarity, Module 2's accept threshold by default). Unidentified tracklets are grouped among
themselves by the same rule. A sighting grouped this way is marked as such, so the operator can
tell it from one Module 2 identified.
"""

from __future__ import annotations

from typing import Any, Callable, Optional

import numpy as np


def _close(a: dict[str, Any], b: dict[str, Any], window_s: float) -> bool:
    """Same camera, and the gap between the two tracklets is at most window_s."""
    if a["camera_id"] != b["camera_id"]:
        return False
    a0, a1 = float(a["ts"]), float(a.get("end_ts") or a["ts"])
    b0, b1 = float(b["ts"]), float(b.get("end_ts") or b["ts"])
    gap = max(0.0, max(a0, b0) - min(a1, b1))
    return gap <= window_s


def group_results(results: list[dict[str, Any]], vector: Callable[[str], Optional[np.ndarray]], window_s: float,
                  min_similarity: float) -> list[dict[str, Any]]:
    """Group ranked tracklet rows into person rows, best first.

    ``results`` are tracklet rows sorted best first, each with tracklet_id, global_id, camera_id,
    ts, end_ts and score. ``vector(tracklet_id)`` returns its unit appearance vector or None.
    Each returned row is the best tracklet of its group with ``other_sightings`` (tracklet id,
    camera, time, and how it was grouped) and ``members`` (every tracklet id of the group).
    """
    rows: list[dict[str, Any]] = []
    by_gid: dict[str, dict[str, Any]] = {}
    members: dict[int, list[dict[str, Any]]] = {}
    # Identified tracklets first, so an unidentified one can join its person's row even when it
    # ranked above every tracklet of that person.
    for r in results:
        gid = r.get("global_id")
        if not gid:
            continue
        if gid in by_gid:
            row = by_gid[gid]
            row["other_sightings"].append({"tracklet_id": r["tracklet_id"], "camera_id": r["camera_id"], "ts": r["ts"], "grouped_by": "person id"})
            members[id(row)].append(r)
        else:
            row = {**r, "other_sightings": []}
            by_gid[gid] = row
            rows.append(row)
            members[id(row)] = [r]
    cache: dict[str, Optional[np.ndarray]] = {}

    def vec(tid: str) -> Optional[np.ndarray]:
        if tid not in cache:
            v = vector(tid)
            cache[tid] = None if v is None else v / max(1e-9, float(np.linalg.norm(v)))
        return cache[tid]

    for r in results:
        if r.get("global_id"):
            continue
        v = vec(r["tracklet_id"])
        best_row, best_sim = None, -1.0
        if v is not None:
            for row in rows:
                for m in members[id(row)]:
                    if not _close(r, m, window_s):
                        continue
                    mv = vec(m["tracklet_id"])
                    if mv is None:
                        continue
                    s = float(v @ mv)
                    if s >= min_similarity and s > best_sim:
                        best_row, best_sim = row, s
        if best_row is None:
            row = {**r, "other_sightings": []}
            rows.append(row)
            members[id(row)] = [r]
            continue
        best_row["other_sightings"].append({"tracklet_id": r["tracklet_id"], "camera_id": r["camera_id"], "ts": r["ts"],
                                            "grouped_by": "similar look, same camera", "similarity": round(best_sim, 4)})
        members[id(best_row)].append(r)
        if r["score"] > best_row["score"]:
            best_row["score"] = r["score"]
    for row in rows:
        row["members"] = [m["tracklet_id"] for m in members[id(row)]]
    rows.sort(key=lambda r: -r["score"])
    return rows
