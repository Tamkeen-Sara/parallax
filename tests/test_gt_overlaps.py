"""Task T5: every overlap lies inside both cameras' usable footage, and candidate windows sit on changeovers."""

from __future__ import annotations

from datetime import datetime

from parallax.pipelines.gt.common import parse_when, ranges_to_text
from parallax.pipelines.gt.overlaps import build_overlaps, camera_pairs, changeovers, usable_by_camera_day

TIMETABLE = [{"weekday": "Thu", "start": "09:00", "end": "09:50"}, {"weekday": "Thu", "start": "10:00", "end": "10:50"}]
LINKS = {"entrance": ["F08"], "corridor": ["F09"], "corridor_doors": {"F09": ["F01"]}}


def row(cam, start, ranges, day="2026-09-17"):
    return {"camera": cam, "date": day, "start_iso": f"{day}T{start}+05:00", "usable_ranges": ranges_to_text(ranges)}


FILES = [row("F08", "08:30:00", [(0, 5400)]),            # 08:30 to 10:00
         row("F09", "08:45:00", [(0, 600), (900, 7200)]),  # 08:45 to 08:55 and 09:00 to 10:45
         row("F01", "09:30:00", [(0, 3600)])]            # 09:30 to 10:30


def inside(ranges, a, b):
    return any(x <= a and b <= y for x, y in ranges)


def test_pairs():
    assert camera_pairs(LINKS) == [("F08", "F09"), ("F09", "F01")]
    assert camera_pairs({"entrance": [], "corridor": []}) == []


def test_changeovers_merge_end_and_next_start():
    marks = [m.strftime("%H:%M") for m in changeovers(TIMETABLE, datetime(2026, 9, 17).date())]
    assert marks == ["09:00", "09:55", "10:50"]


def test_every_overlap_is_inside_both_cameras_with_the_margin():
    overlaps, candidates = build_overlaps(FILES, LINKS, TIMETABLE)
    usable = usable_by_camera_day(FILES)
    assert overlaps and candidates
    for r in overlaps + [{**c, "overlap_start": c["window_start"], "overlap_end": c["window_end"]} for c in candidates]:
        a, b = parse_when(r["overlap_start"]).timestamp(), parse_when(r["overlap_end"]).timestamp()
        for cam in (r["camera_a"], r["camera_b"]):
            assert inside(usable[(cam, r["date"])], a - 120, b + 120), r
    # F08 and F09 share nothing long enough around a changeover after the margin; F09 and F01 share the 09:55 one.
    windows = {(c["camera_a"], c["camera_b"], c["changeover"]) for c in candidates}
    assert windows == {("F09", "F01", "09:55")}
    for c in candidates:
        span = parse_when(c["window_end"]) - parse_when(c["window_start"])
        assert span.total_seconds() == 600


def test_flag_near_changeover():
    overlaps, _ = build_overlaps(FILES, LINKS, TIMETABLE)
    near = [r for r in overlaps if r["near_changeover"] == "yes"]
    far = [r for r in overlaps if r["near_changeover"] == "no"]
    assert near and far
    for r in near:
        start = parse_when(r["overlap_start"])
        assert any(abs((start - parse_when(f"2026-09-17T{m}:00+05:00")).total_seconds()) <= 600 for m in ("09:00", "09:55", "10:50"))
