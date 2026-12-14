"""The companion prior: who a person usually walks with, used as weak evidence (Task 2.11).

Joint assignment already uses co-occurrence as a constraint (two people in one frame cannot be one
person). This module adds the positive side. If identity A has walked with B on several days, then
an ambiguous tracklet that walks beside a reliably identified A is a little more likely to be B
than a stranger.

Rules that keep it safe, all enforced in code:

- An edge counts only after the pair has walked together on at least ``companion_min_days``
  distinct days, so a queue or a lift that puts strangers side by side once does not create one.
- Evidence decays with a half-life, so old habits fade.
- The bonus is capped at ``companion_bonus_steps`` calibrated steps and applies only to an
  ambiguous tracklet. It cannot create an identity and cannot rescue a poor match, because the raw
  score has to be within one bonus of the accept threshold.
- A verdict that used the prior is marked ``companion_supported`` and keeps a lower reliability.
  Such a verdict never feeds the prior itself and never updates the person's appearance profile.
- The graph is an inferred association between pseudonyms. It is used inside matching only, is never
  returned by an API and never shown to an operator, and it is forgotten when an identity goes.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional

import numpy as np

from parallax.core.config import ReIDConfig

DAY_SECONDS = 86400.0
FORGET_BELOW = 0.1  # a day whose decayed weight falls below this share no longer counts as a distinct day


def pair_key(a: str, b: str) -> tuple[str, str]:
    return (a, b) if a <= b else (b, a)


@dataclass
class Edge:
    """Shared walking time between two identities, kept per day so each day can decay on its own."""

    seconds: dict[str, float] = field(default_factory=dict)
    last_ts: dict[str, float] = field(default_factory=dict)

    def add(self, day: str, seconds: float, ts: float) -> None:
        self.seconds[day] = self.seconds.get(day, 0.0) + seconds
        self.last_ts[day] = max(self.last_ts.get(day, ts), ts)

    def decayed(self, now: float, half_life_days: float) -> dict[str, float]:
        out = {}
        for day, sec in self.seconds.items():
            age_days = max(0.0, now - self.last_ts[day]) / DAY_SECONDS
            out[day] = sec * 0.5 ** (age_days / max(1e-6, half_life_days))
        return out


@dataclass
class Trace:
    """The motion of one decided tracklet, kept briefly so later tracklets can be compared with it."""

    tracklet_id: str
    gid: str
    camera_id: str
    start: float
    end: float
    times: np.ndarray
    centres: np.ndarray
    heights: np.ndarray
    reliable: bool


def make_trace(tracklet_id: str, gid: str, camera_id: str, start: float, end: float, boxes: list, times: list, reliable: bool = True) -> Optional[Trace]:
    if len(times) < 3 or len(boxes) != len(times):
        return None
    b = np.asarray(boxes, dtype=np.float64)
    t = np.asarray(times, dtype=np.float64)
    order = np.argsort(t)
    b, t = b[order], t[order]
    centres = np.stack([(b[:, 0] + b[:, 2]) / 2.0, (b[:, 1] + b[:, 3]) / 2.0], axis=1)
    return Trace(tracklet_id, gid, camera_id, float(start), float(end), t, centres, b[:, 3] - b[:, 1], reliable)


def shared_walking_seconds(a: Trace, b: Trace, cfg: ReIDConfig) -> float:
    """Seconds two tracklets on one camera stay close and move alike, or 0 when they do not walk together.

    Close means the centres stay within ``companion_max_distance`` mean box heights for at least 80
    percent of the shared time. Alike means both are moving and their velocities agree in heading
    (cosine at least 0.7) and speed (the slower is at least 60 percent of the faster).
    """
    if a.camera_id != b.camera_id:
        return 0.0
    lo, hi = max(a.times[0], b.times[0]), min(a.times[-1], b.times[-1])
    if hi - lo < cfg.companion_min_seconds:
        return 0.0
    grid = np.arange(lo, hi + 1e-9, 0.5)
    if len(grid) < 3:
        return 0.0
    pa = np.stack([np.interp(grid, a.times, a.centres[:, k]) for k in (0, 1)], axis=1)
    pb = np.stack([np.interp(grid, b.times, b.centres[:, k]) for k in (0, 1)], axis=1)
    height = float(np.mean(np.interp(grid, a.times, a.heights)) + np.mean(np.interp(grid, b.times, b.heights))) / 2.0
    if height < 1.0:
        return 0.0
    close = np.linalg.norm(pa - pb, axis=1) <= cfg.companion_max_distance * height
    if close.mean() < 0.8:
        return 0.0
    dur = float(grid[-1] - grid[0])
    va, vb = (pa[-1] - pa[0]) / dur, (pb[-1] - pb[0]) / dur
    sa, sb = float(np.linalg.norm(va)), float(np.linalg.norm(vb))
    moving = 0.15 * height  # pixels per second, about a slow walk
    if sa < moving or sb < moving:
        return 0.0
    if float(va @ vb) / (sa * sb) < 0.7 or min(sa, sb) / max(sa, sb) < 0.6:
        return 0.0
    return dur


class CompanionGraph:
    def __init__(self, cfg: ReIDConfig):
        self.cfg = cfg
        self.edges: dict[tuple[str, str], Edge] = {}
        self.traces: list[Trace] = []
        self.dirty: set[tuple[str, str]] = set()

    # Recording.
    def record(self, trace: Trace, day: str) -> list[tuple[str, str]]:
        """Compare a newly decided tracklet with the recent ones and add edge evidence.

        Returns the pairs whose edge just started to count (it reached the distinct day minimum).
        Only reliable tracklets with a real identity take part, so a verdict that rested on the
        prior can never strengthen the prior.
        """
        self.traces = [t for t in self.traces if trace.start - t.end <= self.cfg.companion_buffer_seconds]
        new: list[tuple[str, str]] = []
        if trace.reliable:
            for other in self.traces:
                if not other.reliable or other.gid == trace.gid or other.camera_id != trace.camera_id:
                    continue
                secs = shared_walking_seconds(trace, other, self.cfg)
                if secs <= 0:
                    continue
                key = pair_key(trace.gid, other.gid)
                edge = self.edges.setdefault(key, Edge())
                before = self.qualifies(key, trace.start)
                edge.add(day, secs, trace.start)
                self.dirty.add(key)
                if not before and self.qualifies(key, trace.start):
                    new.append(key)
        self.traces.append(trace)
        return new

    # Reading.
    def days(self, key: tuple[str, str], now: float) -> list[str]:
        edge = self.edges.get(key)
        if edge is None:
            return []
        scale = self.cfg.companion_min_seconds
        return [d for d, w in edge.decayed(now, self.cfg.companion_half_life_days).items() if w >= FORGET_BELOW * scale]

    def qualifies(self, key: tuple[str, str], now: float) -> bool:
        return len(self.days(key, now)) >= self.cfg.companion_min_days

    def strength(self, a: str, b: str, now: float) -> dict[str, Any]:
        """Edge evidence between two identities: decayed seconds, distinct days and whether it counts."""
        key = pair_key(a, b)
        edge = self.edges.get(key)
        if edge is None:
            return {"counts": False, "days": 0, "seconds": 0.0, "weight": 0.0}
        dec = edge.decayed(now, self.cfg.companion_half_life_days)
        days = self.days(key, now)
        seconds = float(sum(dec[d] for d in days))
        counts = len(days) >= self.cfg.companion_min_days
        weight = min(1.0, seconds / max(1e-6, self.cfg.companion_full_strength_seconds)) if counts else 0.0
        return {"counts": counts, "days": len(days), "seconds": round(seconds, 2), "weight": round(weight, 4)}

    def anchors_for(self, trace: Trace) -> list[tuple[Trace, float]]:
        """Reliable decided tracklets that walk with this one, with their shared seconds."""
        out = []
        for other in self.traces:
            if other.reliable and other.camera_id == trace.camera_id and other.gid != trace.gid:
                secs = shared_walking_seconds(trace, other, self.cfg)
                if secs > 0:
                    out.append((other, secs))
        return out

    # Maintenance.
    def remap(self, gone: str, keep: str) -> None:
        """An identity was merged into another: carry its edges over."""
        for key in [k for k in self.edges if gone in k]:
            edge = self.edges.pop(key)
            other = key[0] if key[1] == gone else key[1]
            self.dirty.add(key)
            if other == keep:
                continue
            target = self.edges.setdefault(pair_key(keep, other), Edge())
            for day, sec in edge.seconds.items():
                target.add(day, sec, edge.last_ts[day])
            self.dirty.add(pair_key(keep, other))
        for t in self.traces:
            if t.gid == gone:
                t.gid = keep

    def forget(self, gid: str) -> int:
        """Drop every edge that involves an identity; edges live no longer than the identities they link."""
        keys = [k for k in self.edges if gid in k]
        for k in keys:
            del self.edges[k]
            self.dirty.add(k)
        self.traces = [t for t in self.traces if t.gid != gid]
        return len(keys)

    def doc(self, key: tuple[str, str]) -> Optional[dict[str, Any]]:
        edge = self.edges.get(key)
        if edge is None:
            return None
        return {"a": key[0], "b": key[1], "seconds_by_day": {d: round(s, 2) for d, s in edge.seconds.items()}, "last_ts_by_day": edge.last_ts}

    def restore(self, docs: list[dict[str, Any]]) -> None:
        """Load edges saved by ``doc``. Recent traces are short lived and start empty after a restart."""
        for d in docs:
            key = pair_key(d["a"], d["b"])
            self.edges[key] = Edge(
                seconds={day: float(s) for day, s in d.get("seconds_by_day", {}).items()},
                last_ts={day: float(t) for day, t in d.get("last_ts_by_day", {}).items()},
            )
        self.dirty = set()

    def flush_dirty(self) -> list[tuple[tuple[str, str], Optional[dict[str, Any]]]]:
        out = [(k, self.doc(k)) for k in sorted(self.dirty)]
        self.dirty = set()
        return out
