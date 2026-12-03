"""The seeded labelling schedule (docs/gt/BUILD_SPEC.md, task T6; sampling rules of the frozen plan, section 6).

The script, never a person, chooses what gets labelled, so nobody can pick the clips where something visibly
happens. The same inputs and seed always give the same schedule.

Items:
  session     a whole timetabled class, logged with entries, exits and checks; a few also with per person activity
  dense       a 30 second clip with every label; classroom clips come with a class quarter, corridor clips without
  trajectory  a 30 second clip at the same time on each linked camera, after an anchor check
  double      a second, blind copy of a dense clip for a different annotator

Every item lies inside usable footage from the inventory. A whole session (its log and the clips nested inside it)
has one owner, and rooms, weekdays and time bands rotate between the annotators.
"""

from __future__ import annotations

import random
import re
from collections import Counter
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from typing import Optional

from parallax.pipelines.gt.common import CAMPUS_TZ, DEFAULT_SEED, GtError, Range, contains, merge_ranges, parse_when, ranges_from_text

COLUMNS = ["item_id", "type", "camera", "room", "date", "start", "end", "quarter", "section", "course", "stratum", "split",
           "assignee", "double_of", "session_id", "per_person", "videos", "note"]
WEEKDAYS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
CLIP_S = 30.0
GAP_JOIN_S = 10.0            # files this close together count as continuous footage
CORRIDOR_HOURS = (8.5, 17.0)
MINUTES = {"classroom": 40, "corridor": 10, "session": 66, "session_per_person": 90, "trajectory": 10}


@dataclass
class Params:
    annotators: list[str]
    heldout_room: str
    dense_classroom: int = 45
    dense_corridor: int = 30
    sessions: int = 18
    per_person_sessions: int = 7
    trajectory_windows: int = 6
    double_fraction: float = 0.15
    targeted_fraction: float = 0.2
    test_week: Optional[str] = None
    val_week: Optional[str] = None
    seed: int = DEFAULT_SEED


@dataclass
class Footage:
    """Usable footage per camera, as absolute unix ranges, with the files that hold it."""

    ranges: dict[str, list[Range]] = field(default_factory=dict)
    files: dict[str, list[tuple[float, float, str, float]]] = field(default_factory=dict)  # start, end, video_id, brightness
    rooms: dict[str, str] = field(default_factory=dict)

    @classmethod
    def from_inventory(cls, rows: list[dict[str, str]]) -> "Footage":
        f = cls()
        for r in rows:
            if re.fullmatch(r"CR\d+", r.get("room") or ""):  # only classrooms; corridors and entrances have no class
                f.rooms[r["camera"]] = r["room"]
            if not r.get("start_iso") or r.get("class") == "unusable":
                continue
            start = parse_when(r["start_iso"]).timestamp()
            usable = [(start + a, start + b) for a, b in ranges_from_text(r["usable_ranges"])]
            f.ranges.setdefault(r["camera"], []).extend(usable)
            bright = float(r["mean_brightness"]) if r.get("mean_brightness") else 128.0
            for a, b in usable:
                f.files.setdefault(r["camera"], []).append((a, b, r.get("video_id") or r.get("rel_path", ""), bright))
        for cam, ranges in f.ranges.items():
            joined: list[Range] = []
            for a, b in merge_ranges(ranges):
                if joined and a - joined[-1][1] <= GAP_JOIN_S:
                    joined[-1] = (joined[-1][0], b)
                else:
                    joined.append((a, b))
            f.ranges[cam] = joined
        return f

    def covers(self, camera: str, a: float, b: float) -> bool:
        return contains(self.ranges.get(camera, []), a, b)

    def videos(self, camera: str, a: float, b: float) -> list[str]:
        return [v for x, y, v, _ in sorted(self.files.get(camera, [])) if x < b and a < y]

    def brightness(self, camera: str, a: float) -> float:
        for x, y, _, bright in self.files.get(camera, []):
            if x <= a < y:
                return bright
        return 128.0

    def days(self) -> list[date]:
        out = set()
        for ranges in self.ranges.values():
            for a, b in ranges:
                d = datetime.fromtimestamp(a, CAMPUS_TZ).date()
                while d <= datetime.fromtimestamp(b, CAMPUS_TZ).date():
                    out.add(d)
                    d += timedelta(days=1)
        return sorted(out)


def week_of(d: date) -> str:
    y, w, _ = d.isocalendar()
    return f"{y}-W{w:02d}"


def split_weeks(days: list[date], params: Params) -> tuple[str, Optional[str], list[str]]:
    """The test week (latest usable by default) and the validation week (the one before, when two weeks precede)."""
    weeks = sorted({week_of(d) for d in days if d.weekday() < 5})
    if not weeks:
        raise GtError("no usable weekday footage")
    test = params.test_week or weeks[-1]
    earlier = [w for w in weeks if w < test]
    val = params.val_week or (earlier[-1] if len(earlier) >= 2 else None)
    return test, val, weeks


def split_of(d: date, room: str, test: str, val: Optional[str], heldout: str) -> str:
    if room and room == heldout:
        return "test"
    w = week_of(d)
    return "test" if w >= test else "val" if w == val else "train"


def band(t: float) -> str:
    h = datetime.fromtimestamp(t, CAMPUS_TZ)
    minutes = h.hour * 60 + h.minute
    return "morning" if minutes < 11 * 60 else "midday" if minutes < 14 * 60 else "afternoon"


@dataclass
class Session:
    room: str
    camera: str
    day: date
    start: float
    end: float
    section: str
    course: str

    @property
    def id(self) -> str:
        return f"{self.room}_{self.day:%Y%m%d}_{datetime.fromtimestamp(self.start, CAMPUS_TZ):%H%M}"

    @property
    def keys(self) -> dict[str, str]:
        return {"room": self.room, "weekday": WEEKDAYS[self.day.weekday()], "band": band(self.start), "date": self.day.isoformat()}


def _at(d: date, hhmm: str) -> float:
    return datetime.combine(d, datetime.strptime(hhmm, "%H:%M").time(), tzinfo=CAMPUS_TZ).timestamp()


def sessions_with_footage(footage: Footage, timetable: list[dict[str, str]]) -> list[Session]:
    """Every dated class in CR1 to CR7 whose room camera has footage for at least one class quarter."""
    camera_of = {room: cam for cam, room in footage.rooms.items()}
    out = []
    for d in footage.days():
        for r in timetable:
            cam = camera_of.get(r["room"])
            if not cam or r["weekday"] != WEEKDAYS[d.weekday()]:
                continue
            s = Session(r["room"], cam, d, _at(d, r["start"]), _at(d, r["end"]), r["section"], r["course_code"])
            if any(footage.covers(cam, a, b) for a, b in quarters(s)):
                out.append(s)
    return sorted(out, key=lambda s: (s.start, s.room))


def quarters(s: Session) -> list[Range]:
    step = (s.end - s.start) / 4
    return [(s.start + i * step, s.start + (i + 1) * step) for i in range(4)]


class Balance:
    """Counts of chosen items by dimension. The next pick is the candidate whose cells are least used."""

    def __init__(self) -> None:
        self.counts: Counter = Counter()

    def score(self, keys: dict[str, str]) -> tuple:
        weights = {"room": 5, "weekday": 3, "band": 3, "date": 1, "quarter": 3, "camera": 5}
        return (sum(weights.get(k, 1) * self.counts[(k, v)] for k, v in keys.items()),
                max((self.counts[(k, v)] for k, v in keys.items()), default=0))

    def add(self, keys: dict[str, str]) -> None:
        for k, v in keys.items():
            self.counts[(k, v)] += 1


def pick(candidates: list, n: int, balance: Balance, keys, priority=lambda c: 0) -> list:
    """Greedy balanced choice: highest priority first, then the least used cells; ties keep the shuffled order."""
    left = list(candidates)
    chosen = []
    while left and len(chosen) < n:
        best = min(range(len(left)), key=lambda i: (-priority(left[i]), balance.score(keys(left[i])), i))
        c = left.pop(best)
        chosen.append(c)
        balance.add(keys(c))
    return chosen


def choose_sessions(all_sessions: list[Session], footage: Footage, params: Params, rng: random.Random, notes: list[str]) -> list[tuple[Session, bool]]:
    """Whole sessions for the session tier. One per room is marked for per person activity first."""
    full = [s for s in all_sessions if footage.covers(s.camera, s.start, s.end)]
    rng.shuffle(full)
    balance = Balance()
    per_person: list[Session] = []
    for room in sorted({s.room for s in full}):
        if len(per_person) >= min(params.per_person_sessions, params.sessions):
            break
        per_person += pick([s for s in full if s.room == room], 1, balance, lambda s: s.keys)
    rest = [s for s in full if s not in per_person]
    others = pick(rest, params.sessions - len(per_person), balance, lambda s: s.keys)
    if len(per_person) + len(others) < params.sessions:
        notes.append(f"only {len(per_person) + len(others)} of {params.sessions} whole sessions have full usable footage")
    if len(per_person) < params.per_person_sessions:
        notes.append(f"only {len(per_person)} rooms have a full session, so {len(per_person)} sessions record per person activity")
    return [(s, True) for s in per_person] + [(s, False) for s in others]


def clip_in_quarter(s: Session, q: int, footage: Footage, rng: random.Random) -> Optional[Range]:
    lo, hi = quarters(s)[q]
    for _ in range(40):
        start = float(int(rng.uniform(lo, hi - CLIP_S)))
        if footage.covers(s.camera, start, start + CLIP_S):
            return start, start + CLIP_S
    return None


def dense_classroom(all_sessions: list[Session], tier: list[tuple[Session, bool]], footage: Footage, params: Params,
                    rng: random.Random, notes: list[str]) -> list[tuple[Session, int, Range, str]]:
    balance = Balance()
    quarter_balance: Counter = Counter()
    out: list[tuple[Session, int, Range, str]] = []
    used: set[tuple[str, int]] = set()

    def take(s: Session, stratum: str) -> bool:
        order = sorted(range(4), key=lambda q: (quarter_balance[q], rng.random()))  # quarters in rotation
        for q in order:
            if (s.id, q) in used:
                continue
            clip = clip_in_quarter(s, q, footage, rng)
            if clip:
                out.append((s, q + 1, clip, stratum))
                used.add((s.id, q))
                quarter_balance[q] += 1
                balance.add(s.keys)
                return True
        return False

    for s, _ in tier:  # rule 4: dense clips nested inside the whole sessions
        if len(out) >= params.dense_classroom:
            break
        take(s, "uniform")

    remaining = params.dense_classroom - len(out)
    targeted_n = round(params.dense_classroom * params.targeted_fraction)
    pool = [s for s in all_sessions if s.id not in {x[0].id for x in out}]
    rng.shuffle(pool)
    covered = lambda: {x[0].section for x in out}  # noqa: E731

    # Rule 2: every timetabled section at least once, before anything else.
    for section in sorted({s.section for s in pool} - covered()):
        if remaining <= 0:
            break
        options = [s for s in pool if s.section == section]
        for s in pick(options, len(options), Balance(), lambda s: s.keys):
            if take(s, "uniform"):
                pool.remove(s)
                remaining -= 1
                break
    # Targeted stratum: the darkest classroom footage (low light). Covered attire needs a detector and is not used here.
    dark = sorted(pool, key=lambda s: footage.brightness(s.camera, s.start))[: max(1, len(pool) // 5)] if pool else []
    for s in pick(dark, min(targeted_n, remaining), balance_copy(balance), lambda s: s.keys):
        if take(s, "targeted_low_light"):
            pool.remove(s)
            remaining -= 1
    while remaining > 0 and pool:
        s = min(pool, key=lambda s: (balance.score(s.keys), pool.index(s)))
        pool.remove(s)
        if take(s, "uniform"):
            remaining -= 1
    if remaining > 0:
        notes.append(f"only {len(out)} of {params.dense_classroom} classroom clips could be placed in usable footage")
    missing = sorted({s.section for s in all_sessions} - covered())
    if missing:
        notes.append("sections with no dense clip: " + ", ".join(missing))
    return out


def balance_copy(b: Balance) -> Balance:
    c = Balance()
    c.counts = Counter(b.counts)
    return c


def corridor_clips(footage: Footage, params: Params, changeover_times: dict[date, list[float]], rng: random.Random,
                   notes: list[str]) -> list[tuple[str, date, Range, str]]:
    cameras = sorted(c for c in footage.ranges if c not in footage.rooms)
    if not cameras:
        notes.append("no corridor or entrance camera has usable footage, so no corridor clips")
        return []
    cells = []  # (camera, day, hour range) with enough usable footage inside teaching hours
    for cam in cameras:
        for d in footage.days():
            if d.weekday() >= 5:
                continue
            base = datetime.combine(d, datetime.min.time(), tzinfo=CAMPUS_TZ).timestamp()
            h = CORRIDOR_HOURS[0]
            while h < CORRIDOR_HOURS[1]:
                lo, hi = base + h * 3600, base + min(h + 1, CORRIDOR_HOURS[1]) * 3600
                if any(min(hi, b) - max(lo, a) >= CLIP_S for a, b in footage.ranges[cam]):
                    cells.append((cam, d, lo, hi))
                h += 1
    rng.shuffle(cells)
    keys = lambda c: {"camera": c[0], "weekday": WEEKDAYS[c[1].weekday()], "band": band(c[2]), "date": c[1].isoformat()}  # noqa: E731
    targeted_n = round(params.dense_corridor * params.targeted_fraction)
    balance = Balance()
    out: list[tuple[str, date, Range, str]] = []
    taken: list[tuple[str, float]] = []

    def place(cam: str, d: date, lo: float, hi: float, around: Optional[float], stratum: str) -> bool:
        for _ in range(40):
            start = float(int(around + rng.uniform(-90, 60) if around else rng.uniform(lo, hi - CLIP_S)))
            if footage.covers(cam, start, start + CLIP_S) and not any(c == cam and abs(t - start) < 120 for c, t in taken):
                out.append((cam, d, (start, start + CLIP_S), stratum))
                taken.append((cam, start))
                balance.add(keys((cam, d, start, hi)))
                return True
        return False

    # Targeted stratum for corridors: class changeovers, when crowds move.
    marks = [(cam, d, m) for cam in cameras for d, times in changeover_times.items() for m in times if footage.covers(cam, m - 90, m + 90)]
    rng.shuffle(marks)
    for cam, d, m in pick(marks, targeted_n, balance_copy(balance), lambda x: keys((x[0], x[1], x[2], 0))):
        place(cam, d, m - 90, m + 90, m, "targeted_changeover")
    for c in pick(cells, len(cells), balance_copy(balance), keys):
        if len(out) >= params.dense_corridor:
            break
        place(c[0], c[1], c[2], c[3], None, "uniform")
    if len(out) < params.dense_corridor:
        notes.append(f"only {len(out)} of {params.dense_corridor} corridor clips could be placed")
    return out


def trajectory_items(candidates: list[dict[str, str]], footage: Footage, params: Params, rng: random.Random,
                     notes: list[str]) -> list[list[tuple[str, date, Range]]]:
    """Each chosen window gives one clip per linked camera at the same recorded time, centred on the changeover."""
    windows: dict[tuple[str, str], set[str]] = {}
    for c in candidates:
        windows.setdefault((c["date"], c["changeover"]), set()).update([c["camera_a"], c["camera_b"]])
    keys = sorted(windows)
    rng.shuffle(keys)
    chosen = pick(keys, params.trajectory_windows, Balance(), lambda k: {"date": k[0], "band": band(_at(date.fromisoformat(k[0]), k[1]))})
    out = []
    for day, mark in chosen:
        d = date.fromisoformat(day)
        t = _at(d, mark)
        clips = [(cam, d, (t - CLIP_S / 2, t + CLIP_S / 2)) for cam in sorted(windows[(day, mark)]) if footage.covers(cam, t - CLIP_S / 2, t + CLIP_S / 2)]
        if len(clips) >= 2:
            out.append(clips)
    if not candidates:
        notes.append("no trajectory candidates (fill in the camera links and run scripts/gt/overlaps.py)")
    elif len(out) < params.trajectory_windows:
        notes.append(f"only {len(out)} of {params.trajectory_windows} trajectory windows are available")
    return out


def _clock(t: float) -> str:
    return datetime.fromtimestamp(t, CAMPUS_TZ).strftime("%H:%M:%S")


def assign(groups: list[dict], annotators: list[str], rng: random.Random) -> None:
    """Give each group (a session with its nested clips, or a single clip) to one annotator: the least loaded, and
    among equals the one who has seen that room, weekday and time band least."""
    load: Counter = Counter()
    seen: Counter = Counter()
    order = sorted(groups, key=lambda g: -g["minutes"])
    for g in order:
        who = min(annotators, key=lambda a: (load[a] // 60 * 60 + sum(seen[(a, k, v)] for k, v in g["keys"].items()) * 12, load[a], rng.random()))
        for item in g["items"]:
            item["assignee"] = who
        load[who] += g["minutes"]
        for k, v in g["keys"].items():
            seen[(who, k, v)] += 1


def doubles(dense: list[dict], params: Params, rng: random.Random) -> list[dict]:
    """About 15 percent of dense clips a second time, blind, by a different person, spread over days and annotators."""
    n = round(len(dense) * params.double_fraction)
    pool = list(dense)
    rng.shuffle(pool)
    chosen = pick(pool, n, Balance(), lambda r: {"date": r["date"], "camera": r["camera"], "room": r["assignee"]})
    load: Counter = Counter()
    out = []
    for i, r in enumerate(sorted(chosen, key=lambda r: r["item_id"]), 1):
        others = [a for a in params.annotators if a != r["assignee"]]
        if not others:
            break
        who = min(others, key=lambda a: (load[a], rng.random()))
        load[who] += 1
        out.append({**r, "item_id": f"X{i:03d}", "type": "double", "assignee": who, "double_of": r["item_id"], "note": "blind: do not open the other copy"})
    return out


def build_schedule(inventory: list[dict[str, str]], timetable: list[dict[str, str]], candidates: list[dict[str, str]],
                   params: Params, changeover_times: dict[date, list[float]]) -> tuple[list[dict], list[str], dict]:
    if len(params.annotators) < 2:
        raise GtError("at least two annotators are needed for double labelling")
    rng = random.Random(params.seed)
    notes: list[str] = []
    footage = Footage.from_inventory(inventory)
    if not footage.ranges:
        raise GtError("the inventory has no usable footage")
    test, val, weeks = split_weeks(footage.days(), params)
    if val is None:
        notes.append(f"weeks with footage: {', '.join(weeks)}; fewer than two weeks come before the test week, so there is no validation week (set --val-week)")
    if params.heldout_room not in footage.rooms.values():
        notes.append(f"held out room {params.heldout_room} has no footage in the inventory")
    all_sessions = sessions_with_footage(footage, timetable)
    tier = choose_sessions(all_sessions, footage, params, rng, notes)
    classroom = dense_classroom(all_sessions, tier, footage, params, rng, notes)
    corridor = corridor_clips(footage, params, changeover_times, rng, notes)
    trajectories = trajectory_items(candidates, footage, params, rng, notes)

    def base(kind: str, cam: str, d: date, clip: Range, **extra) -> dict:
        room = footage.rooms.get(cam, "")
        return {"type": kind, "camera": cam, "room": room, "date": d.isoformat(), "start": _clock(clip[0]), "end": _clock(clip[1]),
                "quarter": "", "section": "", "course": "", "stratum": "", "split": split_of(d, room, test, val, params.heldout_room),
                "double_of": "", "session_id": "", "per_person": "", "videos": ";".join(footage.videos(cam, *clip)), "note": "",
                "_start": clip[0], "_end": clip[1], **extra}

    items: list[dict] = []
    groups: dict[str, dict] = {}
    for i, (s, per) in enumerate(sorted(tier, key=lambda x: (x[0].start, x[0].room)), 1):
        row = base("session", s.camera, s.day, (s.start, s.end), item_id=f"S{i:03d}", section=s.section, course=s.course,
                   session_id=s.id, per_person="yes" if per else "no", stratum="session")
        items.append(row)
        groups[s.id] = {"items": [row], "keys": s.keys, "minutes": MINUTES["session_per_person" if per else "session"]}
    dense_rows = []
    for i, (s, q, clip, stratum) in enumerate(sorted(classroom, key=lambda x: (x[2][0], x[0].room)), 1):
        row = base("dense", s.camera, s.day, clip, item_id=f"D{i:03d}", quarter=q, section=s.section, course=s.course,
                   stratum=stratum, session_id=s.id)
        items.append(row)
        dense_rows.append(row)
        g = groups.setdefault(s.id, {"items": [], "keys": s.keys, "minutes": 0})
        g["items"].append(row)
        g["minutes"] += MINUTES["classroom"]
    for j, (cam, d, clip, stratum) in enumerate(sorted(corridor, key=lambda x: (x[2][0], x[0])), len(classroom) + 1):
        row = base("dense", cam, d, clip, item_id=f"D{j:03d}", stratum=stratum, session_id=f"{cam}_{d:%Y%m%d}_{_clock(clip[0]).replace(':', '')[:4]}")
        items.append(row)
        dense_rows.append(row)
        groups[row["item_id"]] = {"items": [row], "keys": {"camera": cam, "weekday": WEEKDAYS[d.weekday()], "band": band(clip[0])},
                                  "minutes": MINUTES["corridor"]}
    n = 0
    for w, clips in enumerate(sorted(trajectories, key=lambda c: c[0][2][0]), 1):
        window = []
        for cam, d, clip in clips:
            n += 1
            row = base("trajectory", cam, d, clip, item_id=f"T{n:03d}", stratum="trajectory", session_id=f"W{w:02d}",
                       note="anchor check before labelling")
            items.append(row)
            window.append(row)
        groups[f"W{w:02d}"] = {"items": window, "keys": {"date": window[0]["date"]}, "minutes": MINUTES["trajectory"] * len(window)}

    assign(list(groups.values()), params.annotators, rng)
    items += doubles(dense_rows, params, rng)
    info = {"test_week": test, "val_week": val, "weeks": weeks, "seed": params.seed, "footage": footage}
    return items, notes, info


def outside_usable(items: list[dict], footage: Footage) -> list[str]:
    """Items that are not entirely inside usable footage. The schedule must never have any."""
    return [r["item_id"] for r in items if not footage.covers(r["camera"], r["_start"], r["_end"])]


def balance_tables(items: list[dict]) -> str:
    """Counts by room, weekday, time band, quarter, annotator and split, for the human check."""
    rows = [r for r in items if r["type"] in ("dense", "session", "trajectory")]
    types = ["session", "dense", "trajectory"]

    def table(title: str, key) -> str:
        values = sorted({str(key(r)) for r in rows})
        out = [f"{title:<12}" + "".join(f"{t:>11}" for t in types) + f"{'total':>8}"]
        for v in values:
            counts = [sum(1 for r in rows if str(key(r)) == v and r["type"] == t) for t in types]
            out.append(f"{v:<12}" + "".join(f"{c:>11}" for c in counts) + f"{sum(counts):>8}")
        return "\n".join(out)

    weekday = lambda r: WEEKDAYS[date.fromisoformat(r["date"]).weekday()]  # noqa: E731
    parts = [table("room/camera", lambda r: r["room"] or r["camera"]), table("weekday", weekday), table("band", lambda r: band(r["_start"])),
             table("quarter", lambda r: r["quarter"] or "-"), table("annotator", lambda r: r["assignee"]), table("split", lambda r: r["split"])]
    cross = Counter((r["assignee"], r["room"] or r["camera"]) for r in rows)
    people = sorted({r["assignee"] for r in rows})
    rooms = sorted({r["room"] or r["camera"] for r in rows})
    parts.append("\n".join([f"{'room by':<12}" + "".join(f"{p[:10]:>11}" for p in people)]
                           + [f"{x:<12}" + "".join(f"{cross[(p, x)]:>11}" for p in people) for x in rooms]))
    hours = Counter()
    for r in items:
        kind = "session_per_person" if r["per_person"] == "yes" else "session" if r["type"] == "session" else \
            "trajectory" if r["type"] == "trajectory" else "classroom" if r["room"] else "corridor"
        hours[r["assignee"]] += MINUTES[kind]
    parts.append("estimated hours by annotator (placeholder minutes): " + ", ".join(f"{a} {m / 60:.1f}" for a, m in sorted(hours.items())))
    parts.append(f"double labelled copies: {sum(1 for r in items if r['type'] == 'double')}")
    return "\n\n".join(parts)
