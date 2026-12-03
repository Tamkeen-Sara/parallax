"""Times when linked cameras both have usable footage, split around class changeovers (docs/gt/BUILD_SPEC.md, T5).

File times only nominate candidates. They show that both cameras were recording, not that the same people are in
view, because clocks may differ and some cameras may record only on motion. The anchor check of the plan settles that
before a window is labelled. A margin (two minutes by default) is cut from both ends of every overlap so that a
small clock difference does not push a window outside one camera's footage.
"""

from __future__ import annotations

from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any

import yaml

from parallax.pipelines.gt.common import CAMPUS_TZ, GtError, Range, intersect_ranges, merge_ranges, parse_when, ranges_from_text

NEAR_MINUTES = 10
WINDOW_MINUTES = 10
MARGIN_S = 120.0
WEEKDAY_NAMES = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
OVERLAP_COLUMNS = ["date", "camera_a", "camera_b", "overlap_start", "overlap_end", "near_changeover"]
CANDIDATE_COLUMNS = ["date", "camera_a", "camera_b", "changeover", "window_start", "window_end"]


def camera_pairs(links: dict[str, Any]) -> list[tuple[str, str]]:
    """Entrance to corridor, corridor to each classroom door it leads to, and any extra pair."""
    entrance, corridor = links.get("entrance") or [], links.get("corridor") or []
    pairs = [(e, c) for e in entrance for c in corridor]
    for c, doors in (links.get("corridor_doors") or {}).items():
        pairs += [(c, d) for d in doors or []]
    pairs += [tuple(p) for p in links.get("extra_pairs") or []]
    seen, out = set(), []
    for a, b in pairs:
        if a != b and frozenset((a, b)) not in seen:
            seen.add(frozenset((a, b)))
            out.append((a, b))
    return out


def load_links(path: str | Path) -> dict[str, Any]:
    p = Path(path)
    if not p.exists():
        raise GtError(f"camera links file not found: {p}")
    return yaml.safe_load(p.read_text(encoding="utf-8")) or {}


def usable_by_camera_day(files: list[dict[str, str]]) -> dict[tuple[str, str], list[Range]]:
    """(camera, date) to merged absolute (unix) usable ranges."""
    out: dict[tuple[str, str], list[Range]] = {}
    for f in files:
        if not f.get("start_iso"):
            continue
        start = parse_when(f["start_iso"]).timestamp()
        for a, b in ranges_from_text(f["usable_ranges"]):
            out.setdefault((f["camera"], f["date"]), []).append((start + a, start + b))
    return {k: merge_ranges(v) for k, v in out.items()}


def changeovers(timetable_rows: list[dict[str, str]], day: date) -> list[datetime]:
    """Times when classes change on that weekday. An end and a start close together count as one changeover in the middle."""
    name = WEEKDAY_NAMES[day.weekday()]
    marks = sorted({r[k] for r in timetable_rows if r["weekday"] == name for k in ("start", "end")})
    times = [datetime.combine(day, datetime.strptime(m, "%H:%M").time(), tzinfo=CAMPUS_TZ) for m in marks]
    grouped: list[list[datetime]] = []
    for t in times:
        if grouped and t - grouped[-1][-1] <= timedelta(minutes=NEAR_MINUTES):
            grouped[-1].append(t)
        else:
            grouped.append([t])
    return [g[0] + (g[-1] - g[0]) / 2 for g in grouped]


def _iso(ts: float) -> str:
    return datetime.fromtimestamp(ts, CAMPUS_TZ).isoformat(timespec="seconds")


def build_overlaps(files: list[dict[str, str]], links: dict[str, Any], timetable_rows: list[dict[str, str]],
                   margin_s: float = MARGIN_S) -> tuple[list[dict], list[dict]]:
    """Overlap rows (split into near changeover or not) and the 10 minute candidate windows."""
    usable = usable_by_camera_day(files)
    days = sorted({d for _, d in usable})
    overlaps: list[dict] = []
    candidates: list[dict] = []
    for a, b in camera_pairs(links):
        for d in days:
            both = intersect_ranges(usable.get((a, d), []), usable.get((b, d), []))
            both = [(x + margin_s, y - margin_s) for x, y in both if y - x > 2 * margin_s]
            if not both:
                continue
            marks = changeovers(timetable_rows, date.fromisoformat(d))
            near = merge_ranges([(m.timestamp() - NEAR_MINUTES * 60, m.timestamp() + NEAR_MINUTES * 60) for m in marks])
            for x, y in both:
                cuts = intersect_ranges([(x, y)], near)
                edges = sorted({x, y, *[v for c in cuts for v in c]})
                for lo, hi in zip(edges, edges[1:]):
                    if hi - lo < 1:
                        continue
                    flag = any(p <= lo and hi <= q for p, q in cuts)
                    overlaps.append({"date": d, "camera_a": a, "camera_b": b, "overlap_start": _iso(lo), "overlap_end": _iso(hi),
                                     "near_changeover": "yes" if flag else "no"})
                for m in marks:
                    half = WINDOW_MINUTES * 30
                    lo, hi = m.timestamp() - half, m.timestamp() + half
                    if x <= lo and hi <= y:
                        candidates.append({"date": d, "camera_a": a, "camera_b": b, "changeover": m.strftime("%H:%M"),
                                           "window_start": _iso(lo), "window_end": _iso(hi)})
    return overlaps, candidates
