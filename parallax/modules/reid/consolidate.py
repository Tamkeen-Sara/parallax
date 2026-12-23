"""Offline consolidation: revisit past identity decisions with everything seen since.

The live module decides each tracklet once, when it closes, against the gallery as it was then.
Winning multi-camera tracking systems instead cluster all tracklets under spatio-temporal
constraints and re-assign afterwards (for example anchor-guided clustering with iterative
re-assignment, AI City Challenge 2023). This pass does the same at intervals:

1. **Unassigned tracklets.** A tracklet left ambiguous is compared with every identity through
   that identity's own tracklets (the mean of the ``k`` highest similarities), not through a few
   stored outfits. It joins the best identity when that identity is feasible (never seen at the
   same time on a camera that does not overlap, no impossible move between zones), scores at
   least ``accept`` and leads the runner-up by ``margin``.
2. **Split identities.** Two identities that were never seen in conflict and whose tracklets match
   at ``merge`` or above (same linkage) are merged, the best pair first.

Only appearance vectors already computed are used, so a pass costs milliseconds.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

from parallax.modules.reid.gallery import FACE_SAME_MIN, Gallery


@dataclass
class Seen:
    """One decided tracklet as consolidation needs it."""

    app: np.ndarray
    camera_id: str
    start: float
    end: float
    gid: Optional[str]
    quality: float = 1.0


def _members(seen: dict[str, Seen], gallery: Gallery) -> dict[str, list[np.ndarray]]:
    """Appearance vectors per identity. Leaving poor views (small or partial crops) out of the
    comparison was tried on the campus site and was unstable across thresholds, so all are used."""
    members: dict[str, list[np.ndarray]] = {}
    for s in seen.values():
        if s.gid and s.gid in gallery.ids:
            members.setdefault(s.gid, []).append(s.app)
    return members


def _link(app: np.ndarray, members: list[np.ndarray], k: int) -> float:
    sims = np.sort(np.stack(members) @ app)[::-1]
    return float(sims[: min(k, len(sims))].mean())


def assign_unassigned(gallery: Gallery, seen: dict[str, Seen], accept: float, margin: float, k: int = 3) -> list[tuple[str, str, float]]:
    """(tracklet id, identity, score) for each ambiguous tracklet that now has a clear identity."""
    members = _members(seen, gallery)
    out = []
    for tid, s in seen.items():
        if s.gid is not None:
            continue
        cands = sorted(
            ((_link(s.app, m, k), gid) for gid, m in members.items() if gallery.feasible(gallery.ids[gid], s.camera_id, s.start, s.end)),
            reverse=True,
        )
        if not cands:
            continue
        best, gid = cands[0]
        second = cands[1][0] if len(cands) > 1 else -1.0
        if best >= accept and best - second >= margin:
            out.append((tid, gid, round(best, 4)))
    return out


def find_merges(gallery: Gallery, seen: dict[str, Seen], merge: float, k: int = 3) -> list[tuple[str, str, float]]:
    """(kept identity, absorbed identity, linkage) for identities that are one person, best first."""
    members = _members(seen, gallery)
    gids = sorted(members, key=lambda g: gallery.ids[g].created_ts)
    pairs = []
    for i, a in enumerate(gids):
        A = np.stack(members[a])
        for b in gids[i + 1 :]:
            sims = np.sort((A @ np.stack(members[b]).T).ravel())[::-1]
            link = float(sims[: min(k, len(sims))].mean())
            if link >= merge:
                pairs.append((link, a, b))
    pairs.sort(reverse=True)
    merged: set[str] = set()
    out = []
    for link, a, b in pairs:
        if a in merged or b in merged:
            continue
        ia, ib = gallery.ids[a], gallery.ids[b]
        if any(not gallery.feasible(ib, cam, s, e) for s, e, cam in ia.intervals):
            continue
        # Appearance alone cannot tell apart two people dressed alike; with the face channel on,
        # two identities whose faces differ are not merged.
        if gallery.face_weight_max > 0 and ia.face is not None and ib.face is not None and float(ia.face @ ib.face) < FACE_SAME_MIN:
            continue
        out.append((a, b, round(link, 4)))
        merged.update((a, b))
    return out
