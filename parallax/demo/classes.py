"""A synthetic week of classes, so the Insights classes screen can be built and shown before campus
data is connected (Phase A P2, "built on synthetic data now").

Everything here is invented: two classrooms and a corridor, two sections, a timetable, and
pseudonymous students (S01 and so on) and teachers (T1, T2) whose behaviour is drawn from a seeded
random generator. No footage, frame or campus record is read or written. Every record carries the
producer ``synthetic``, and the site file sets ``analytics.synthetic: true`` so the web app says on
every screen that these numbers are invented and are not results.

The generator writes the timetable and room map into the output folder and the records into the
site's store, through the same ``parallax.analytics.campus.record_*`` functions the annotation tool
and the Phase B behaviour models use, so the screen reads exactly what campus data will look like.
"""

from __future__ import annotations

import random
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

from parallax.analytics import campus

TIMETABLE = """room,weekday,start,end,section,course_code,course_title
Room 1,mon,09:00,10:00,DEMO-A,DS-101,Introduction to Data Science
Room 1,mon,11:00,12:30,DEMO-B,DS-205,Probability and Statistics
Room 2,tue,09:00,10:30,DEMO-B,DS-210,Databases
Room 1,tue,14:00,15:00,DEMO-A,DS-120,Linear Algebra
Room 2,wed,10:00,11:00,DEMO-A,DS-101,Introduction to Data Science
Room 1,wed,12:00,13:30,DEMO-B,DS-205,Probability and Statistics
Room 2,thu,09:00,10:30,DEMO-A,DS-120,Linear Algebra
Room 1,thu,11:00,12:00,DEMO-B,DS-210,Databases
Room 2,fri,09:00,10:00,DEMO-B,DS-205,Probability and Statistics
"""

ROOMS = """camera_id,room,kind
demo_r1_front,Room 1,classroom
demo_r1_back,Room 1,classroom
demo_r2_front,Room 2,classroom
demo_corridor,Corridor,corridor
demo_entrance,Entrance,entrance
"""

SECTION_SIZE = 24
BIN_S = 120.0
STUDENT_ACTIVITIES = ("writing", "reading", "using_laptop", "talking", "hand_raised", "none")


def _section_people(section: str) -> list[str]:
    prefix = "A" if section.endswith("A") else "B"
    return [f"S{prefix}{i:02d}" for i in range(1, SECTION_SIZE + 1)]


def build(ctx: Any, out_dir: str | Path, week_start: str = "2026-11-30", seed: int = 7) -> dict[str, int]:
    """Write the timetable and room map into ``out_dir`` and one synthetic week of records into
    the site's store. Returns how many records of each kind were written."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "timetable.csv").write_text(TIMETABLE, encoding="utf-8")
    (out / "rooms.csv").write_text(ROOMS, encoding="utf-8")
    tz = ZoneInfo(ctx.settings.timetable.timezone)
    rng = random.Random(seed)
    counts = {"behaviour": 0, "scene_state": 0, "passage": 0, "notable": 0}
    monday = datetime.fromisoformat(week_start).replace(tzinfo=tz)
    cams = {"Room 1": ["demo_r1_front", "demo_r1_back"], "Room 2": ["demo_r2_front"]}
    days = ["mon", "tue", "wed", "thu", "fri"]
    # Each student keeps the same things with them all week; a few habits differ per person.
    kit = {p: {o for o, share in (("laptop", 0.45), ("backpack", 0.6), ("bag", 0.2)) if rng.random() < share}
           for s in ("DEMO-A", "DEMO-B") for p in _section_people(s)}
    phone_habit = {p: rng.choice((0.02, 0.05, 0.1, 0.25)) for p in kit}

    slots = [line.split(",") for line in TIMETABLE.strip().splitlines()[1:]]
    busy: dict[str, list[tuple[float, float]]] = {r: [] for r in cams}
    for room, day, start, end, section, _code, _title in slots:
        date = monday + timedelta(days=days.index(day))
        h0, m0 = map(int, start.split(":"))
        h1, m1 = map(int, end.split(":"))
        t0 = date.replace(hour=h0, minute=m0).timestamp()
        t1 = date.replace(hour=h1, minute=m1).timestamp()
        busy[room].append((t0, t1))
        teacher = "T1" if section == "DEMO-A" else "T2"
        people = _section_people(section)
        absent = set(rng.sample(people, rng.randint(1, 5)))
        late = {p: rng.uniform(600, 1500) for p in rng.sample([p for p in people if p not in absent], rng.randint(1, 4))}
        early = {p: rng.uniform(900, 1800) for p in rng.sample([p for p in people if p not in absent and p not in late], rng.randint(0, 3))}
        for k in range(int((t1 - t0) // BIN_S)):
            t = t0 + k * BIN_S
            cam = cams[room][k % len(cams[room])]
            for p in people:
                if p in absent or t < t0 + late.get(p, 0) or t > t1 - early.get(p, 0):
                    continue
                if rng.random() < 0.12:
                    continue  # out of view of the camera for this sample
                r = rng.random()
                act = "using_phone" if r < phone_habit[p] else "head_down" if r < phone_habit[p] + 0.06 else rng.choice(STUDENT_ACTIVITIES)
                campus.record_behaviour(ctx, cam, t + rng.uniform(0, 30), p, "student", "sitting", act, objects=kit[p], producer="synthetic")
                counts["behaviour"] += 1
            share = (t - t0) / (t1 - t0)
            ta = "at_board" if share < 0.1 else "writing_on_board" if share < 0.4 else rng.choice(("explaining", "presenting", "explaining"))
            campus.record_behaviour(ctx, cams[room][0], t + 40, teacher, "teacher", "standing", teacher_activity=ta, producer="synthetic")
            counts["behaviour"] += 1
        for p in people:
            if p in absent:
                continue
            campus.record_passage(ctx, "demo_corridor", t0 - rng.uniform(30, 300) + late.get(p, 0), p, "in", producer="synthetic")
            campus.record_passage(ctx, "demo_corridor", t1 - early.get(p, 0) + rng.uniform(10, 200), p, "out", producer="synthetic")
            counts["passage"] += 2
    # Room state every five minutes over the teaching day, with a break between classes.
    for d in range(5):
        date = monday + timedelta(days=d)
        for room, room_cams in cams.items():
            t = date.replace(hour=8).timestamp()
            stop = date.replace(hour=17).timestamp()
            while t < stop:
                on = any(a <= t < b for a, b in busy[room])
                near = any(b <= t < b + 900 or a - 600 <= t < a for a, b in busy[room])
                state = "class_in_progress" if on else "break" if near else "other_activity" if rng.random() < 0.05 else "empty"
                light = "low" if date.replace(hour=16).timestamp() <= t else "normal"
                campus.record_scene(ctx, room_cams[0], t, state, lighting=light, producer="synthetic")
                counts["scene_state"] += 1
                t += 300
    for family, day, hour in (("safety", 1, 10), ("movement", 3, 12), ("object", 4, 9)):
        t = (monday + timedelta(days=day)).replace(hour=hour, minute=20).timestamp()
        campus.record_notable(ctx, "demo_corridor", t, t + 45, family, producer="synthetic")
        counts["notable"] += 1
    ctx.log.append("synthetic_classes_built", "demo", {"week_start": week_start, "seed": seed, "counts": counts})
    return counts
