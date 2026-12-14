"""Fingerprints of what a run produced, to check that two runs agree.

Rule 5 of Phase A: the same footage, bundles and config give the same identities and events. The
digests below turn the stored results into one hash each, sorted by footage time, so two runs can be
compared with one string. Fields that record when something happened on the wall clock, or what an
operator did afterwards (acknowledging an alert), are left out because they are not results of the
footage.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any

# Event payload fields written by operators or by the wall clock, not by the pipeline.
OPERATOR_FIELDS = ("acked_by", "acked_at")


def _hash(rows: list[Any]) -> str:
    return hashlib.sha256(json.dumps(rows, sort_keys=True, default=str).encode()).hexdigest()


def event_rows(store: Any) -> list[dict[str, Any]]:
    rows = []
    for e in store.query("event", limit=10_000_000, newest_first=False):
        payload = {k: v for k, v in (e.get("payload") or {}).items() if k not in OPERATOR_FIELDS}
        rows.append(
            {
                "event_id": e["event_id"],
                "kind": e["kind"],
                "camera_id": e["camera_id"],
                "ts_start": round(float(e["ts_start"]), 3),
                "ts_end": round(float(e["ts_end"]), 3),
                "status": e["status"],
                "severity": e["severity"],
                "tier": e.get("tier"),
                "score": e.get("score"),
                "tracklet_ids": sorted(e.get("tracklet_ids") or []),
                "payload": payload,
            }
        )
    rows.sort(key=lambda r: (r["ts_start"], r["event_id"]))
    return rows


def identity_rows(store: Any) -> list[list[Any]]:
    """(tracklet id, camera, start, global id, verdict) for every stored tracklet, by time."""
    rows = [
        [d["tracklet_id"], d["camera_id"], round(float(d["start_ts"]), 3), d.get("global_id"), d.get("verdict")]
        for d in store.query("tracklet", limit=10_000_000, newest_first=False)
    ]
    rows.sort(key=lambda r: (r[2], r[0]))
    return rows


def run_digest(store: Any) -> dict[str, Any]:
    events, ids = event_rows(store), identity_rows(store)
    return {
        "events": len(events),
        "event_digest": _hash(events),
        "tracklets": len(ids),
        "identity_digest": _hash(ids),
    }
