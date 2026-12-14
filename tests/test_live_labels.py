"""Live labels: one id per person in a frame, and event clips that mark the event."""

from types import SimpleNamespace

import numpy as np

from parallax.live import clips
from parallax.modules.base import FrameContext
from parallax.modules.reid.module import ReIDModule


def _frame(labels):
    fc = FrameContext("cam01", 10, 100.0, np.zeros((8, 8, 3), np.uint8), [], [])
    fc.track_labels.update(labels)
    return fc


def _module(clean_by_track):
    segs = {("cam01", tid): SimpleNamespace(clean_n=n, tentative=None) for tid, n in clean_by_track.items()}
    return SimpleNamespace(builder=SimpleNamespace(active=segs))


def test_an_id_is_shown_on_one_box_per_frame():
    fc = _frame({
        1: {"global_id": "P6", "label": "P6", "tentative": True},
        2: {"global_id": "P6", "label": "P6", "tentative": True},
        3: {"global_id": "P2", "label": "P2", "tentative": True},
    })
    ReIDModule._one_id_per_person(_module({1: 4, 2: 20, 3: 5}), fc)
    shown = [lab["global_id"] for lab in fc.track_labels.values()]
    assert shown.count("P6") == 1 and fc.track_labels[2]["global_id"] == "P6"
    assert fc.track_labels[1]["label"] == "..." and fc.track_labels[3]["global_id"] == "P2"


def test_a_decided_id_beats_a_tentative_one():
    fc = _frame({
        1: {"global_id": "P1", "label": "P1", "tentative": False},
        2: {"global_id": "P1", "label": "P1", "tentative": True},
    })
    ReIDModule._one_id_per_person(_module({1: 2, 2: 50}), fc)
    assert fc.track_labels[1]["global_id"] == "P1" and fc.track_labels[2]["global_id"] is None


def test_event_clip_marks_the_person_while_the_event_lasts():
    img = np.zeros((120, 160, 3), np.uint8)
    track = {"id": "t1", "gid": "P3", "label": "P3", "hl": True, "ts": np.array([0.0, 10.0]), "boxes": np.array([[20, 30, 60, 110], [20, 30, 60, 110]], np.float32)}
    event = {"kind": "fall", "ts_start": 5.0, "ts_end": 5.0, "bbox": None}
    assert clips._event_active(event, 5.5) and not clips._event_active(event, 9.5)
    assert clips._event_label(event) == "FALL"
    clips._draw_tracks(img, [track], 5.0, 1.0, event)
    # The highlighted box is drawn in the event colour, just outside the body.
    edge = 20 - clips.BOX_GAP
    assert tuple(img[70, edge]) == clips.EVENT_RED
    plain = np.zeros_like(img)
    clips._draw_tracks(plain, [track], 9.5, 1.0, None)
    assert tuple(plain[70, edge]) != clips.EVENT_RED
