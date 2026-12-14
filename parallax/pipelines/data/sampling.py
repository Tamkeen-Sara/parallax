"""Sampling plan for manual ground truth.

Nobody can label two weeks of multi-camera footage, so a person labels a plan: a fixed, reproducible choice of
windows. The plan has three tiers.

  A (dense)   a few whole timetabled classes, every label type, plus the corridor and entrance cameras around them
              so that people can be followed from room to room.
  B (sampled) short windows spread across every camera, weekday and hour, so the numbers describe the whole
              timetable and not only the busy or interesting parts.
  C (events)  a window around every machine alarm, plus an equal number of random windows where nothing was
              flagged, so that missed events and false alarms can both be counted.

A window is a reference, `(video_id, start_s, end_s)`, never a copy of pixels. The same seed and the same inputs
always give the same plan, so the choice cannot be tuned after seeing results. This module only reads the footage
index and the timetable and never touches the footage itself.
"""

from __future__ import annotations

import csv
import random
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path
from typing import Iterable, Optional
from zoneinfo import ZoneInfo

from parallax.core.sitetime import to_ts
from parallax.core.timetable import WEEKDAYS, Slot, Timetable

PLAN_COLUMNS = ["window_id", "tier", "reason", "camera_code", "video_id", "start_s", "end_s", "local_start", "weekday",
                "room", "section", "course_code", "session_id"]


@dataclass(frozen=True)
class Coverage:
    """One video's stretch of true time, from the corrected start time and the duration."""

    video_id: str
    camera_code: str
    start: float  # unix seconds
    end: float


@dataclass
class Window:
    tier: str
    reason: str
    camera_code: str
    video_id: str
    start_s: float
    end_s: float
    abs_start: float
    room: str = ""
    section: str = ""
    course_code: str = ""
    session_id: str = ""
    window_id: str = ""


@dataclass
class Plan:
    windows: list[Window] = field(default_factory=list)
    seed: int = 0
    notes: list[str] = field(default_factory=list)

    def minutes(self, tier: Optional[str] = None) -> float:
        return sum((w.end_s - w.start_s) for w in self.windows if tier is None or w.tier == tier) / 60.0


def coverage_from_index(rows: Iterable[dict]) -> list[Coverage]:
    out = []
    for r in rows:
        t, d = r.get("corrected_start_time") or r.get("start_time"), r.get("duration_s")
        if r.get("status") not in (None, "", "ok") or not t or not d:
            continue
        s = to_ts(datetime.fromisoformat(t))
        out.append(Coverage(r["video_id"], r["camera_code"], s, s + float(d)))
    return sorted(out, key=lambda c: (c.camera_code, c.start))


def _cut(cover: list[Coverage], camera: str, a: float, b: float) -> list[tuple[Coverage, float, float]]:
    """The parts of [a, b] that a camera's videos actually cover, as (video, start_s, end_s) offsets in each video."""
    parts = []
    for c in cover:
        if c.camera_code != camera:
            continue
        lo, hi = max(a, c.start), min(b, c.end)
        if hi - lo >= 1.0:
            parts.append((c, lo - c.start, hi - c.start))
    return parts


def _add(plan: Plan, cover, camera, a, b, tier, reason, slot: Optional[Slot] = None, session_id: str = "") -> int:
    n = 0
    for c, s, e in _cut(cover, camera, a, b):
        plan.windows.append(Window(tier, reason, camera, c.video_id, round(s, 1), round(e, 1), c.start + s,
                                   slot.room if slot else "", slot.section if slot else "", slot.course_code if slot else "", session_id))
        n += 1
    return n


def _overlaps(taken: list[tuple[str, float, float]], camera: str, a: float, b: float) -> bool:
    return any(c == camera and a < y and x < b for c, x, y in taken)


def plan_tier_a(tt: Timetable, cover: list[Coverage], rng: random.Random, sessions: int, around_min: float,
                camera_of_room: dict[str, list[str]], open_cameras: list[str], plan: Plan) -> None:
    """Pick whole classes so that every (room, weekday, hour) stratum is represented before any repeats."""
    first = min((c.start for c in cover), default=None)
    last = max((c.end for c in cover), default=None)
    if first is None:
        plan.notes.append("no footage in the index, so no tier A sessions")
        return
    z = ZoneInfo(tt.tz)
    day0, day1 = datetime.fromtimestamp(first, z), datetime.fromtimestamp(last, z)
    cands = []
    for s in tt.slots:
        for a, b in tt.occurrences(s, day0, day1):
            cams = camera_of_room.get(s.room, [])
            if cams and all(_cut(cover, c, a, b) for c in cams[:1]) and b <= last + 1 and a >= first - 1:
                cands.append((s, a, b))
    rng.shuffle(cands)
    seen: dict[tuple, int] = {}
    chosen = []
    for _ in range(min(sessions, len(cands))):
        # The least represented stratum wins, so rooms, weekdays and hours spread out; ties fall to the shuffle order.
        best = min(cands, key=lambda c: (seen.get((c[0].room,), 0) * 2 + seen.get((c[0].weekday,), 0) + seen.get((c[0].start.hour,), 0), cands.index(c)))
        cands.remove(best)
        s = best[0]
        for key in ((s.room,), (s.weekday,), (s.start.hour,)):
            seen[key] = seen.get(key, 0) + 1
        chosen.append(best)
    for s, a, b in sorted(chosen, key=lambda c: c[1]):
        sid = f"{s.room}-{datetime.fromtimestamp(a, z):%Y%m%d-%H%M}"
        for cam in camera_of_room[s.room]:
            _add(plan, cover, cam, a, b, "A", "whole class", s, sid)
        for cam in open_cameras:  # people leave the room, so the corridor and entrances around it are labelled too
            _add(plan, cover, cam, a - around_min * 60, b + around_min * 60, "A", "around a class", s, sid)
    if len(chosen) < sessions:
        plan.notes.append(f"only {len(chosen)} of {sessions} requested tier A sessions have footage for their room")


def plan_tier_b(tt: Timetable, cover: list[Coverage], rng: random.Random, budget_min: float, window_min: float,
                plan: Plan) -> None:
    """One short window per (camera, day, hour) cell, drawn round robin across cameras until the budget is spent."""
    taken = [(w.camera_code, w.abs_start, w.abs_start + (w.end_s - w.start_s)) for w in plan.windows]
    z = ZoneInfo(tt.tz)
    cells: dict[str, list[tuple[float, float]]] = {}
    for c in cover:
        t = datetime.fromtimestamp(c.start, z).replace(minute=0, second=0, microsecond=0)
        while t.timestamp() < c.end:
            lo, hi = max(t.timestamp(), c.start), min((t + timedelta(hours=1)).timestamp(), c.end)
            if hi - lo >= window_min * 60:
                cells.setdefault(c.camera_code, []).append((lo, hi))
            t += timedelta(hours=1)
    for v in cells.values():
        rng.shuffle(v)
    want = window_min * 60
    spent = 0.0
    queues = {k: list(v) for k, v in sorted(cells.items())}
    while spent < budget_min * 60 and any(queues.values()):
        for cam, q in queues.items():
            if not q or spent >= budget_min * 60:
                continue
            lo, hi = q.pop()
            a = lo + rng.random() * max(0.0, (hi - lo) - want)
            if _overlaps(taken, cam, a, a + want):
                continue
            if _add(plan, cover, cam, a, a + want, "B", "sampled hour") :
                taken.append((cam, a, a + want))
                spent += want


def plan_tier_c(cover: list[Coverage], rng: random.Random, events: list[dict], pad_s: float, normal_ratio: float,
                plan: Plan) -> None:
    """A window around each machine alarm and as many random quiet windows as ratio times the alarms."""
    taken = [(w.camera_code, w.abs_start, w.abs_start + (w.end_s - w.start_s)) for w in plan.windows]
    flagged: list[tuple[str, float]] = []
    for ev in events:
        cam, ts = ev["camera_code"], float(ev["ts"])
        flagged.append((cam, ts))
        if _add(plan, cover, cam, ts - pad_s, ts + pad_s, "C", f"alarm {ev.get('kind', '')}".strip()):
            taken.append((cam, ts - pad_s, ts + pad_s))
    need = int(round(len(events) * normal_ratio))
    pool = [c for c in cover if c.end - c.start > 4 * pad_s]
    tries = 0
    made = 0
    while made < need and pool and tries < need * 50:
        tries += 1
        c = rng.choice(pool)
        a = c.start + rng.random() * (c.end - c.start - 2 * pad_s)
        b = a + 2 * pad_s
        near_alarm = any(cam == c.camera_code and abs(ts - (a + pad_s)) < 3 * pad_s for cam, ts in flagged)
        if near_alarm or _overlaps(taken, c.camera_code, a, b):
            continue
        if _add(plan, cover, c.camera_code, a, b, "C", "quiet comparison window"):
            taken.append((c.camera_code, a, b))
            made += 1
    if made < need:
        plan.notes.append(f"only {made} of {need} quiet comparison windows could be placed")


def build_plan(tt: Timetable, index_rows: list[dict], events: Optional[list[dict]] = None, seed: int = 20261115,
               a_sessions: int = 6, a_around_min: float = 10.0, b_budget_min: float = 240.0, b_window_min: float = 5.0,
               c_pad_s: float = 30.0, c_normal_ratio: float = 1.0) -> Plan:
    """Build the whole plan. Cameras are matched to rooms by camera code, using the room map's camera ids."""
    rng = random.Random(seed)
    cover = coverage_from_index(index_rows)
    plan = Plan(seed=seed)
    by_room: dict[str, list[str]] = {}
    open_cams: list[str] = []
    for cam, room in tt.rooms.camera_room.items():
        by_room.setdefault(room, []).append(cam)
        if tt.rooms.room_kind.get(room) in ("corridor", "entrance"):
            open_cams.append(cam)
    known = {c.camera_code for c in cover}
    missing = sorted(set(tt.rooms.camera_room) - known)
    if missing:
        plan.notes.append("no footage in the index for camera(s): " + ", ".join(missing))
    plan_tier_a(tt, cover, rng, a_sessions, a_around_min, by_room, sorted(open_cams), plan)
    plan_tier_b(tt, cover, rng, b_budget_min, b_window_min, plan)
    plan_tier_c(cover, rng, events or [], c_pad_s, c_normal_ratio, plan)
    plan.windows.sort(key=lambda w: (w.tier, w.abs_start, w.camera_code))
    for i, w in enumerate(plan.windows, 1):
        w.window_id = f"{w.tier}{i:04d}"
    return plan


def write_plan(plan: Plan, out_csv: str | Path, tz: str = "Asia/Karachi") -> Path:
    z = ZoneInfo(tz)
    p = Path(out_csv)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=PLAN_COLUMNS)
        w.writeheader()
        for x in plan.windows:
            when = datetime.fromtimestamp(x.abs_start, z)
            w.writerow({"window_id": x.window_id, "tier": x.tier, "reason": x.reason, "camera_code": x.camera_code,
                        "video_id": x.video_id, "start_s": x.start_s, "end_s": x.end_s, "local_start": when.isoformat(timespec="seconds"),
                        "weekday": WEEKDAYS[when.weekday()], "room": x.room, "section": x.section,
                        "course_code": x.course_code, "session_id": x.session_id})
    return p


def read_events(path: str | Path) -> list[dict]:
    """Machine alarms as a CSV with camera_code, ts (unix seconds) and optionally kind."""
    with open(path, newline="", encoding="utf-8-sig") as f:
        return [r for r in csv.DictReader(f)]
