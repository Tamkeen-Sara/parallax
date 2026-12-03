"""Task T6: the schedule is reproducible, balanced, inside usable footage, and follows the ownership and split rules."""

from __future__ import annotations

from collections import Counter
from datetime import date, timedelta

import pytest

from parallax.pipelines.gt.common import ranges_to_text
from parallax.pipelines.gt.overlaps import changeovers
from parallax.pipelines.gt.schedule import Footage, Params, balance_tables, build_schedule, outside_usable, week_of

ROOMS = {f"F0{i}": f"CR{i}" for i in range(1, 8)}
DAYS = [date(2026, 9, 17) + timedelta(days=i) for i in range(14) if (date(2026, 9, 17) + timedelta(days=i)).weekday() < 5]
SLOTS = [("09:00", "09:50"), ("10:00", "10:50"), ("11:00", "11:50"), ("14:00", "14:50"), ("15:00", "15:50")]


def inventory():
    rows = []
    for cam in [*ROOMS, "F08", "F09", "F10"]:
        for d in DAYS:
            rows.append({"camera": cam, "room": ROOMS.get(cam, ""), "date": d.isoformat(), "start_iso": f"{d}T08:30:00+05:00",
                         "class": "clean", "usable_ranges": ranges_to_text([(0, 8.5 * 3600)]), "video_id": f"{cam}-{d}",
                         "mean_brightness": "60" if cam == "F03" else "120"})
    return rows


def timetable():
    rows = []
    for i, room in enumerate(ROOMS.values()):
        for w, day in enumerate(["Mon", "Tue", "Wed", "Thu", "Fri"]):
            for j, (a, b) in enumerate(SLOTS):
                rows.append({"room": room, "weekday": day, "start": a, "end": b, "section": f"SEC-{(i * 3 + w + j) % 17}", "course_code": "C1"})
    return rows


CANDIDATES = [{"date": d.isoformat(), "camera_a": "F08", "camera_b": "F09", "changeover": m} for d in DAYS for m in ("09:55", "10:55", "13:55")]
TT = timetable()
MARKS = {d: [m.timestamp() for m in changeovers(TT, d)] for d in DAYS}


def run(**kw):
    params = Params(annotators=["Tamkeen", "Sana", "Furqan"], heldout_room="CR5", **kw)
    return build_schedule(inventory(), TT, CANDIDATES, params, MARKS)


def strip(items):
    return [{k: v for k, v in r.items() if not k.startswith("_")} for r in items]


def test_same_seed_same_schedule():
    assert strip(run()[0]) == strip(run()[0])
    assert strip(run(seed=1)[0]) != strip(run()[0])


def test_counts_and_inside_usable_footage():
    items, notes, info = run()
    count = Counter(r["type"] for r in items)
    assert count["session"] == 18 and count["dense"] == 75 and count["double"] == round(75 * 0.15)
    assert count["trajectory"] == 12, "six windows, two cameras each"
    assert sum(1 for r in items if r["per_person"] == "yes") == 7
    assert len({r["room"] for r in items if r["per_person"] == "yes"}) == 7, "one per room"
    assert outside_usable(items, info["footage"]) == []
    assert "items outside" not in balance_tables(items)


def test_balance_of_rooms_weekdays_bands_quarters_and_sections():
    items, _, _ = run()
    classroom = [r for r in items if r["type"] == "dense" and r["room"]]
    assert len(classroom) == 45
    rooms = Counter(r["room"] for r in classroom)
    assert max(rooms.values()) - min(rooms.values()) <= 3, rooms
    quarters = Counter(r["quarter"] for r in classroom)
    assert set(quarters) == {1, 2, 3, 4} and max(quarters.values()) - min(quarters.values()) <= 2
    weekdays = Counter(date.fromisoformat(r["date"]).weekday() for r in classroom)
    assert max(weekdays.values()) - min(weekdays.values()) <= 4, weekdays
    assert len({r["section"] for r in classroom}) == 17, "every section at least once"
    assert any(r["stratum"] == "targeted_low_light" for r in classroom)
    corridor = [r for r in items if r["type"] == "dense" and not r["room"]]
    assert len(corridor) == 30 and {r["camera"] for r in corridor} == {"F08", "F09", "F10"}


def test_one_owner_per_session_and_doubles_go_to_someone_else():
    items, _, _ = run()
    by_session = {}
    for r in items:
        if r["type"] != "double" and r["room"] and r["session_id"]:
            by_session.setdefault(r["session_id"], set()).add(r["assignee"])
    assert all(len(v) == 1 for v in by_session.values())
    originals = {r["item_id"]: r for r in items}
    for r in items:
        if r["type"] == "double":
            assert r["assignee"] != originals[r["double_of"]]["assignee"]
    load = Counter(r["assignee"] for r in items if r["type"] != "double")
    assert max(load.values()) - min(load.values()) <= 12, load
    nested = {r["session_id"] for r in items if r["type"] == "session"} & {r["session_id"] for r in items if r["type"] == "dense"}
    assert len(nested) >= 15, "dense clips are nested inside the whole sessions"


def test_splits_by_week_with_the_held_out_room_always_test():
    items, _, info = run()
    assert info["test_week"] == week_of(max(DAYS)) and info["val_week"] and info["val_week"] < info["test_week"]
    for r in items:
        d = date.fromisoformat(r["date"])
        if r["room"] == "CR5":
            assert r["split"] == "test"
        elif week_of(d) == info["test_week"]:
            assert r["split"] == "test"
        elif week_of(d) == info["val_week"]:
            assert r["split"] == "val"
        else:
            assert r["split"] == "train"


def test_unusable_footage_is_never_scheduled():
    rows = inventory()
    for r in rows:
        if r["camera"] == "F02":
            r["class"] = "unusable"
    items, notes, info = build_schedule(rows, TT, [], Params(annotators=["a", "b"], heldout_room="CR5"), MARKS)
    assert not any(r["camera"] == "F02" for r in items)
    assert outside_usable(items, info["footage"]) == []
    assert any("trajectory" in n for n in notes)
