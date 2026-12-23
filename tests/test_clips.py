"""Footage clips: an event or a sighting resolves to the right recording and time window."""

from datetime import datetime
from zoneinfo import ZoneInfo

import cv2
import numpy as np
import pytest

from parallax.core.config import Settings, StoreConfig
from parallax.core.context import Context
from parallax.core.schemas import Camera
from parallax.live.clips import ClipError, make_clip, resolve_window

FPS = 10
START = datetime(2026, 9, 1, 9, 0, 0, tzinfo=ZoneInfo("Asia/Karachi"))  # the site's clock, not the machine's


def _video(path, seconds: int) -> None:
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (160, 120))
    for i in range(seconds * FPS):
        img = np.zeros((120, 160, 3), np.uint8)
        cv2.putText(img, str(i), (10, 80), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
        w.write(img)
    w.release()


@pytest.fixture
def ctx(tmp_path):
    src = tmp_path / "cam01_20260901T090000.mp4"
    _video(src, 30)
    settings = Settings(
        site="test",
        cameras=[Camera(camera_id="cam01", name="Gate", source=str(src))],
        store=StoreConfig(url=f"sqlite:///{tmp_path / 'p.db'}", evidence_dir=str(tmp_path / "evidence"), eventlog_path=str(tmp_path / "log.jsonl"), artifacts_dir=str(tmp_path / "artifacts")),
    )
    return Context.from_settings(settings)


def _frames(path) -> int:
    cap = cv2.VideoCapture(str(path))
    n = 0
    while cap.read()[0]:
        n += 1
    return n


def test_event_clip_is_padded_and_clamped_to_the_recording(ctx):
    t0 = START.timestamp()
    ctx.store.put("event", "ev-1", {"event_id": "ev-1", "camera_id": "cam01", "ts_start": t0 + 5, "ts_end": t0 + 6})
    w = resolve_window(ctx, ref="events/ev-1.jpg")
    assert w["camera_id"] == "cam01"
    ref = make_clip(ctx, w["camera_id"], w["ts_from"], w["ts_to"])
    path = ctx.store.evidence_path(ref)
    assert ref.endswith(".webm") and path.exists()
    # Ten seconds of padding after the event, clipped to the recording start before it: 0 to 16 s.
    assert abs(_frames(path) - 16 * FPS) <= 2


def test_sighting_clip_is_found_from_its_thumbnail(ctx):
    t0 = START.timestamp()
    ctx.store.put("tracklet", "cam01:3:40", {"tracklet_id": "cam01:3:40", "camera_id": "cam01", "start_ts": t0 + 10, "end_ts": t0 + 14, "thumb_ref": "thumbs/cam01_3_40.jpg"}, camera_id="cam01", ts=t0 + 10)
    w = resolve_window(ctx, ref="thumbs/cam01_3_40.jpg")
    assert (w["ts_from"], w["ts_to"]) == (t0 + 7, t0 + 17)
    ref = make_clip(ctx, w["camera_id"], w["ts_from"], w["ts_to"])
    assert abs(_frames(ctx.store.evidence_path(ref)) - 10 * FPS) <= 2
    assert make_clip(ctx, w["camera_id"], w["ts_from"], w["ts_to"]) == ref


def test_clip_draws_tracked_people_with_their_ids(ctx):
    t0 = START.timestamp()
    tid = "cam01:5:100"
    ctx.store.put("tracklet", tid, {"tracklet_id": tid, "camera_id": "cam01", "start_ts": t0 + 10, "end_ts": t0 + 14, "global_id": "P4", "verdict": "known", "thumb_ref": "thumbs/cam01_5_100.jpg"}, camera_id="cam01", ts=t0 + 10)
    ctx.store.put("track_boxes", tid, {"tracklet_id": tid, "camera_id": "cam01", "ts": [t0 + 10, t0 + 14], "boxes": [[40, 30, 120, 110], [40, 30, 120, 110]]}, camera_id="cam01", ts=t0 + 10)
    w = resolve_window(ctx, tracklet_id=tid)
    ref = make_clip(ctx, w["camera_id"], w["ts_from"], w["ts_to"], w["highlight"])
    cap = cv2.VideoCapture(str(ctx.store.evidence_path(ref)))
    cap.set(cv2.CAP_PROP_POS_FRAMES, 5 * FPS)  # two seconds into the sighting
    ok, img = cap.read()
    assert ok
    # The box edge is drawn in the identity colour where the source frame is black.
    assert img[70, 34:39].max() > 80
    # A change of identity yields a new clip rather than the cached one.
    ctx.store.put("tracklet", tid, {"tracklet_id": tid, "camera_id": "cam01", "start_ts": t0 + 10, "end_ts": t0 + 14, "global_id": "P9", "verdict": "known", "thumb_ref": "thumbs/cam01_5_100.jpg"}, camera_id="cam01", ts=t0 + 10)
    assert make_clip(ctx, w["camera_id"], w["ts_from"], w["ts_to"], w["highlight"]) != ref


def test_an_event_lasting_hours_is_cut_from_the_recording_where_it_starts(ctx):
    t0 = START.timestamp()
    # A bag left in place for three hours: the middle of the event is far past the recording's end.
    ctx.store.put("event", "ev-long", {"event_id": "ev-long", "camera_id": "cam01", "ts_start": t0 + 15, "ts_end": t0 + 3 * 3600})
    w = resolve_window(ctx, event_id="ev-long")
    ref = make_clip(ctx, w["camera_id"], w["ts_from"], w["ts_to"])
    # Cut from the event's start (minus the padding) to the end of the 30 second recording.
    assert abs(_frames(ctx.store.evidence_path(ref)) - 25 * FPS) <= 2


def test_unknown_subjects_and_uncovered_times_are_refused(ctx):
    with pytest.raises(ClipError) as e:
        resolve_window(ctx, ref="thumbs/nobody.jpg")
    assert e.value.status == 404
    with pytest.raises(ClipError):
        resolve_window(ctx)
    with pytest.raises(ClipError) as e:
        make_clip(ctx, "cam01", START.timestamp() + 3600, START.timestamp() + 3610)
    assert "covers" in str(e.value)
    with pytest.raises(ClipError):
        make_clip(ctx, "cam09", START.timestamp(), START.timestamp() + 5)


def test_neutral_clip_boxes_the_target_without_drawing_any_identity(ctx):
    t0 = START.timestamp()
    for tid, gid, box in (("cam01:5:100", "P4", [40, 30, 120, 110]), ("cam01:6:101", "P9", [5, 5, 30, 60])):
        ctx.store.put("tracklet", tid, {"tracklet_id": tid, "camera_id": "cam01", "start_ts": t0 + 10, "end_ts": t0 + 14, "global_id": gid, "verdict": "known"}, camera_id="cam01", ts=t0 + 10)
        ctx.store.put("track_boxes", tid, {"tracklet_id": tid, "camera_id": "cam01", "ts": [t0 + 10, t0 + 14], "boxes": [box, box]}, camera_id="cam01", ts=t0 + 10)
    plain = make_clip(ctx, "cam01", t0 + 9, t0 + 15, ["cam01:5:100"])
    neutral = make_clip(ctx, "cam01", t0 + 9, t0 + 15, ["cam01:5:100"], neutral=True)
    assert neutral != plain and neutral.endswith("_n.webm")
    cap = cv2.VideoCapture(str(ctx.store.evidence_path(neutral)))
    cap.set(cv2.CAP_PROP_POS_FRAMES, 3 * FPS)
    ok, img = cap.read()
    assert ok
    # The target's box edge is orange (BGR 0, 150, 255, within codec loss); the other person's is grey.
    # Row 95 is below the white frame number of the test video, which crosses the edge higher up.
    edge = img[95, 33:40].astype(int)
    target_edge = edge[(edge[:, 2] - edge[:, 0]).argmax()]
    other_edge = img[30, 5].astype(int)
    assert target_edge[2] > 120 and target_edge[2] - target_edge[0] > 60
    assert abs(other_edge[0] - other_edge[2]) < 40


def test_a_clip_can_draw_a_description_under_each_person_and_run_past_a_minute(ctx):
    t0 = START.timestamp()
    tid = "cam01:7:200"
    ctx.store.put("tracklet", tid, {"tracklet_id": tid, "camera_id": "cam01", "start_ts": t0 + 2, "end_ts": t0 + 28, "global_id": "P1", "verdict": "known"}, camera_id="cam01", ts=t0 + 2)
    ctx.store.put("track_boxes", tid, {"tracklet_id": tid, "camera_id": "cam01", "ts": [t0 + 2, t0 + 28], "boxes": [[40, 30, 120, 100]] * 2}, camera_id="cam01", ts=t0 + 2)
    plain = make_clip(ctx, "cam01", t0, t0 + 30)
    described = make_clip(ctx, "cam01", t0, t0 + 30, describe={tid: "a person in a blue shirt"})
    assert plain != described, "the description changes what is drawn, so it is cut again"
    assert abs(_frames(ctx.store.evidence_path(described)) - 30 * FPS) <= 3


def _one_person(ctx, box, frame_size=None):
    t0 = START.timestamp()
    ctx.settings.cameras[0].frame_size = frame_size
    tid = "cam01:7:100"
    ctx.store.put("tracklet", tid, {"tracklet_id": tid, "camera_id": "cam01", "start_ts": t0 + 10, "end_ts": t0 + 14, "global_id": "P4"}, ts=t0 + 10, camera_id="cam01")
    ctx.store.put("track_boxes", tid, {"tracklet_id": tid, "camera_id": "cam01", "ts": [t0 + 10, t0 + 14], "boxes": [box] * 2}, ts=t0 + 10, camera_id="cam01")
    return t0, tid


def _drawn_at(monkeypatch, ctx, t0, tid, **kw):
    """The outlines drawn on the clip, as (x1, y1, x2, y2, line width)."""
    import parallax.live.clips as clips

    seen = []
    real = cv2.rectangle

    def spy(img, a, b, colour, thick=1, *rest):
        if thick > 0:
            seen.append((*a, *b, thick))
        return real(img, a, b, colour, thick, *rest)

    monkeypatch.setattr(clips.cv2, "rectangle", spy)
    make_clip(ctx, "cam01", t0 + 10, t0 + 14, [tid], **kw)
    return seen[0]


def test_boxes_land_on_the_person_when_the_recording_is_a_reduced_copy(ctx, monkeypatch):
    """The boxes were measured on a 320 x 240 original; the file on disk is its 160 x 120 copy."""
    t0, tid = _one_person(ctx, [200, 100, 240, 200], (320, 240))
    x1, y1, x2, y2, _ = _drawn_at(monkeypatch, ctx, t0, tid)
    assert (x1, y1, x2, y2) == (96, 46, 124, 104)  # half the size, and four pixels outside the body


def test_the_box_of_a_small_person_is_a_thin_line_outside_the_body(ctx, monkeypatch):
    t0, tid = _one_person(ctx, [100, 60, 108, 84])
    x1, y1, x2, y2, thick = _drawn_at(monkeypatch, ctx, t0, tid)
    assert thick == 1 and x1 < 100 and y1 < 60 and x2 > 108 and y2 > 84


def test_the_review_clip_is_enlarged_around_the_person(ctx, monkeypatch):
    t0, tid = _one_person(ctx, [100, 60, 108, 84])
    x1, y1, x2, y2, _ = _drawn_at(monkeypatch, ctx, t0, tid, neutral=True)
    assert 70 <= (y2 - y1) - 8 <= 73  # 24 pixels tall in the recording, three times that in the clip
    assert x1 > 0 and y1 > 0 and x2 < 160 and y2 < 120
