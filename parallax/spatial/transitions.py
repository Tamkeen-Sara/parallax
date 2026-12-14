"""Camera to camera transition times (Phase A P3).

When one identity leaves camera A and next appears on camera B, the gap is one observed transit of
the pair. Over a site's tracks these give, for each directed pair, how long the walk usually takes
and how fast it can be done. Module 2 uses the fast end as a feasibility prior: a candidate identity
that would have had to cross from A to B much faster than anyone was ever seen to is not the
person. Only direct moves count (a gap between zero and ``max_gap_s``); a longer gap is a person who
went somewhere unseen, not a walk between the two cameras. A pair needs ``min_moves`` moves before it
constrains anything, and the floor is a low percentile rather than the minimum, so a single wrong
match in the tracks it was learned from cannot forbid real moves.
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable, Optional

import numpy as np

FLOOR_PERCENTILE = 5.0


def moves(tracklets: Iterable[dict[str, Any]], key: str = "global_id", max_gap_s: float = 600.0) -> list[dict[str, Any]]:
    """Every direct move between two different cameras by one identity (``key`` names the identity
    field: ``global_id`` for the platform's answer, ``gt_identity`` for ground truth)."""
    by_id: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for t in tracklets:
        who = t.get(key)
        if who and (key != "global_id" or t.get("verdict") in (None, "known", "unknown")):
            by_id[str(who)].append(t)
    out = []
    for who, ts in by_id.items():
        ts.sort(key=lambda t: (t["start_ts"], t["end_ts"]))
        for a, b in zip(ts, ts[1:]):
            gap = b["start_ts"] - a["end_ts"]
            if a["camera_id"] != b["camera_id"] and 0.0 <= gap <= max_gap_s:
                out.append({"identity": who, "from_camera": a["camera_id"], "to_camera": b["camera_id"], "transit_s": round(gap, 3),
                            "left_ts": a["end_ts"], "from_tracklet": a.get("tracklet_id"), "to_tracklet": b.get("tracklet_id")})
    return out


def learn(tracklets: Iterable[dict[str, Any]], key: str = "global_id", max_gap_s: float = 600.0, min_moves: int = 3) -> dict[str, Any]:
    """Transit statistics per directed camera pair; ``floor_s`` is set only for pairs with enough moves."""
    pairs: dict[tuple[str, str], list[float]] = defaultdict(list)
    for m in moves(tracklets, key, max_gap_s):
        pairs[(m["from_camera"], m["to_camera"])].append(m["transit_s"])
    rows = []
    for (a, b), gaps in sorted(pairs.items()):
        g = np.array(gaps)
        rows.append({"from_camera": a, "to_camera": b, "moves": len(g), "min_s": round(float(g.min()), 2),
                     "p05_s": round(float(np.percentile(g, 5)), 2), "median_s": round(float(np.median(g)), 2),
                     "p90_s": round(float(np.percentile(g, 90)), 2),
                     "floor_s": round(float(np.percentile(g, FLOOR_PERCENTILE)), 2) if len(g) >= min_moves else None})
    return {"key": key, "max_gap_s": max_gap_s, "min_moves": min_moves, "floor_percentile": FLOOR_PERCENTILE, "pairs": rows,
            "moves": sum(r["moves"] for r in rows)}


def save(table: dict[str, Any], path: str | Path) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".part")
    tmp.write_text(json.dumps(table, indent=2), encoding="utf-8")
    tmp.replace(p)
    return p


class TransitPrior:
    """The fastest believable transit of each learned pair, for Module 2's feasibility check."""

    def __init__(self, floors: dict[tuple[str, str], float], slack_s: float = 2.0):
        self.floors = floors
        self.slack_s = slack_s

    @classmethod
    def load(cls, path: Optional[str], slack_s: float = 2.0) -> Optional["TransitPrior"]:
        if not path or not Path(path).is_file():
            return None
        table = json.loads(Path(path).read_text(encoding="utf-8"))
        floors = {(r["from_camera"], r["to_camera"]): float(r["floor_s"]) for r in table.get("pairs", []) if r.get("floor_s") is not None}
        return cls(floors, slack_s) if floors else None

    def impossible(self, from_camera: str, to_camera: str, gap_s: float) -> bool:
        """Whether leaving ``from_camera`` and arriving at ``to_camera`` ``gap_s`` later is faster
        than the pair allows. A pair without a floor never forbids anything."""
        floor = self.floors.get((from_camera, to_camera))
        return floor is not None and gap_s >= 0.0 and gap_s < floor - self.slack_s
