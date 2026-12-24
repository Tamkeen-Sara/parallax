"""Camera topology for Module 2: which cameras connect, and how long the walk between them takes.

A site lists its direct links, each with the shortest and the longest believable transit in
seconds, for example on site campus_gpu every classroom opens onto the ground floor corridor
(``[["cr01", "ug01", 3, 120], ...]``) and no classroom opens onto another. Module 2 uses it twice:

1. Feasibility. Between two cameras of the topology, the shortest believable time is the
   shortest path through the links (the sum of their minimum transits), and never less than
   ``indirect_min_s`` when the cameras are not directly linked. A match that would need a faster
   move is ruled out, like a match to someone seen elsewhere at the same moment. Two cameras with
   no path between them are never ruled out by the topology, because the cameras do not cover
   every way through the building.
2. A transit prior. A person who leaves a classroom and shows up on the corridor a few seconds
   later is very likely the person who left: when a candidate identity was last seen on a camera
   directly linked to this one, and the gap falls inside the link's transit window, the candidate
   receives a bonus, as long as its own score is already plausible (see ``Gallery.transit_bonus``).

Everything is off when no links are given.
"""

from __future__ import annotations

import heapq
from typing import Any, Optional


class Topology:
    def __init__(self, links: list[Any], indirect_min_s: float = 0.0):
        self.direct: dict[tuple[str, str], tuple[float, float]] = {}
        adj: dict[str, dict[str, float]] = {}
        for link in links or []:
            a, b, lo, hi = str(link[0]), str(link[1]), float(link[2]), float(link[3])
            self.direct[(a, b)] = self.direct[(b, a)] = (lo, hi)
            adj.setdefault(a, {})[b] = lo
            adj.setdefault(b, {})[a] = lo
        self.cameras = set(adj)
        self.indirect_min_s = float(indirect_min_s)
        self.shortest: dict[tuple[str, str], float] = {}
        for src in adj:
            dist = {src: 0.0}
            heap = [(0.0, src)]
            while heap:
                d, u = heapq.heappop(heap)
                if d > dist.get(u, float("inf")):
                    continue
                for v, w in adj[u].items():
                    if d + w < dist.get(v, float("inf")):
                        dist[v] = d + w
                        heapq.heappush(heap, (d + w, v))
            for dst, d in dist.items():
                if dst != src:
                    self.shortest[(src, dst)] = d if (src, dst) in self.direct else max(d, self.indirect_min_s)

    @property
    def active(self) -> bool:
        return bool(self.direct)

    def linked(self, a: str, b: str) -> bool:
        return (a, b) in self.direct

    def window(self, a: str, b: str) -> Optional[tuple[float, float]]:
        return self.direct.get((a, b))

    def too_fast(self, a: str, b: str, gap_s: float) -> bool:
        """Whether moving between cameras ``a`` and ``b`` in ``gap_s`` seconds is faster than the topology allows."""
        if a == b or gap_s < 0:
            return False
        floor = self.shortest.get((a, b))
        return floor is not None and gap_s < floor
