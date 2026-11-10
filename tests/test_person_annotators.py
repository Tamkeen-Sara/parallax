"""The person annotators: the perception annotator (with a fake detector) and Grounded SAM 2 (with a fake model).

These tests check the conversion and bookkeeping logic. They do not say anything about how accurate
the real models are; real numbers come from scripts/eval_person_annotators.py on a public clip.
"""

from __future__ import annotations

import warnings

import numpy as np
import pytest

from parallax.perception.detectors import Detections
from parallax.pipelines.data import annotate as ann
from parallax.pipelines.data.annotate import ANNOTATORS, GroundedSAM2Annotator, PerceptionAnnotator, make_annotator, mask_to_xywh


class FakeDetector:
    """One person walking right at 4 pixels per frame, plus a second one that is visible only for the first two frames."""

    def __init__(self):
        self.n = 0

    def detect(self, frame):
        x = 10 + 4 * self.n
        self.n += 1
        boxes = [[x, 20, x + 30, 100]]
        if self.n <= 2:
            boxes.append([200, 20, 230, 100])
        return Detections(np.array(boxes, np.float32), np.full(len(boxes), 0.9, np.float32), ["person"] * len(boxes))


def test_registry_has_all_three():
    assert {"motion", "perception", "grounded_sam2"} <= set(ANNOTATORS)


def test_perception_makes_mot_rows_with_stable_ids(monkeypatch):
    monkeypatch.setattr(PerceptionAnnotator, "_build", lambda self: FakeDetector())
    a = make_annotator("perception", {"detector": "yolox", "min_hits": 3})
    rows = a.annotate((np.zeros((120, 320, 3), np.uint8) for _ in range(12)), fps=10.0)
    assert rows, "the walking person should produce a track"
    assert min(r.frame for r in rows) >= 1  # MOT frames are 1-based
    assert len({r.track_id for r in rows}) == 1  # the two frame visitor is dropped by min_hits
    first = sorted(rows, key=lambda r: r.frame)[:2]
    assert first[1].x > first[0].x
    assert rows[0].mot_line().count(",") == 9


def test_perception_stride_keeps_real_frame_numbers(monkeypatch):
    monkeypatch.setattr(PerceptionAnnotator, "_build", lambda self: FakeDetector())
    a = make_annotator("perception", {"detector": "yolox", "stride": 3, "min_hits": 1})
    rows = a.annotate((np.zeros((120, 320, 3), np.uint8) for _ in range(10)), fps=30.0)
    assert {r.frame for r in rows} <= {1, 4, 7, 10}


def test_perception_auto_prefers_rfdetr_then_yolox_then_warns_for_motion(monkeypatch):
    import importlib.util as iu

    real = iu.find_spec
    monkeypatch.setattr(iu, "find_spec", lambda n, *a, **k: object() if n == "rfdetr" else real(n, *a, **k))
    assert PerceptionAnnotator().resolved == "rfdetr"
    monkeypatch.setattr(iu, "find_spec", lambda n, *a, **k: object() if n == "rtmlib" else (None if n == "rfdetr" else real(n, *a, **k)))
    assert PerceptionAnnotator().resolved == "yolox"
    monkeypatch.setattr(iu, "find_spec", lambda n, *a, **k: None if n in ("rfdetr", "rtmlib") else real(n, *a, **k))
    with pytest.warns(RuntimeWarning, match="falling back to the motion detector"):
        a = PerceptionAnnotator()
    assert a.resolved == "motion"
    assert a.describe()["params"]["resolved_detector"] == "motion"  # the fallback is written to the manifest, not hidden


def test_perception_refuses_the_weak_tracker(monkeypatch):
    import parallax.perception.tracking as tr

    monkeypatch.setattr(PerceptionAnnotator, "_build", lambda self: FakeDetector())
    monkeypatch.setattr(tr.PersonTracker, "__init__", lambda self, *a, **k: (setattr(self, "backend", "iou"), setattr(self, "fallback_reason", "x"))[0])
    with pytest.raises(RuntimeError, match="ByteTrack is unavailable"):
        make_annotator("perception", {"detector": "yolox"}).start(10.0, (120, 320))


def rect(h, w, x, y, bw, bh):
    m = np.zeros((h, w), bool)
    m[y:y + bh, x:x + bw] = True
    return m


class FakeBackend:
    """Detects on the first frame of each chunk and moves every mask two pixels right per frame."""

    def __init__(self, per_chunk):
        self.per_chunk = per_chunk  # list of lists of (label, x, y)
        self.calls = 0
        self.h, self.w = 60, 200

    def detect(self, image, prompts, box_threshold, text_threshold):
        items = self.per_chunk[min(self.calls, len(self.per_chunk) - 1)]
        self.calls += 1
        return [{"xyxy": (x, y, x + 20, y + 30), "label": lbl, "score": 0.9} for lbl, x, y in items]

    def segment(self, image, boxes):
        return [rect(self.h, self.w, int(b[0]), int(b[1]), 20, 30) for b in boxes]

    def propagate(self, frames, init):
        for i in range(len(frames)):
            yield i, {oid: np.roll(m, 2 * i, axis=1) for oid, m in init.items()}


def frames(n):
    return (np.zeros((60, 200, 3), np.uint8) for _ in range(n))


def test_mask_to_xywh():
    assert mask_to_xywh(rect(60, 200, 5, 6, 10, 20)) == (5.0, 6.0, 10.0, 20.0)
    assert mask_to_xywh(np.zeros((5, 5), bool)) is None


def test_gsam2_rows_and_ids_across_chunks():
    # Chunk 1 sees person A at x=10. Chunk 2 starts 6 frames later: A has moved to x=22 and a new person B appears.
    be = FakeBackend([[("person", 10, 5)], [("person", 22, 5), ("person", 100, 5)]])
    a = GroundedSAM2Annotator(chunk=6, backend=be, min_hits=2, match_iou=0.3)
    rows = a.annotate(frames(12), fps=10.0)
    ids = sorted({r.track_id for r in rows})
    assert ids == [1, 2]
    a_rows = [r for r in rows if r.track_id == 1]
    assert [r.frame for r in a_rows] == list(range(1, 13))  # one id across both chunks, 1-based frames
    assert a_rows[0].x == 10.0 and a_rows[1].x == 12.0 and a_rows[0].w == 20.0 and a_rows[0].h == 30.0
    assert min(r.frame for r in rows if r.track_id == 2) == 7  # B is found at the start of chunk 2


def test_gsam2_bags_get_their_own_id_range():
    be = FakeBackend([[("person", 10, 5), ("bag", 100, 5)]])
    rows = GroundedSAM2Annotator(prompts="person. bag.", chunk=5, backend=be, min_hits=2, bag_id_offset=10000).annotate(frames(5), fps=10.0)
    assert sorted({r.track_id for r in rows}) == [1, 10000]


def test_gsam2_drops_short_tracks_and_handles_no_detections():
    assert GroundedSAM2Annotator(chunk=5, backend=FakeBackend([[]])).annotate(frames(5), fps=10.0) == []
    rows = GroundedSAM2Annotator(chunk=5, backend=FakeBackend([[("person", 10, 5)]]), min_hits=10).annotate(frames(5), fps=10.0)
    assert rows == []


def test_gsam2_stride_samples_frames():
    be = FakeBackend([[("person", 10, 5)]])
    rows = GroundedSAM2Annotator(chunk=100, stride=2, backend=be, min_hits=1).annotate(frames(8), fps=10.0)
    assert [r.frame for r in rows] == [1, 3, 5, 7]


def test_real_backend_fails_with_install_instructions_not_a_stub_error():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with pytest.raises((RuntimeError, FileNotFoundError)) as e:
            make_annotator("grounded_sam2", {}).start(10.0, (60, 200))
    assert "not enabled in this environment" not in str(e.value)
    assert "sam2" in str(e.value).lower() or "checkpoint" in str(e.value).lower()


def test_manifest_describe_lists_params():
    d = make_annotator("grounded_sam2", {"prompts": "person. bag."}).describe()
    assert d["annotator"] == "grounded_sam2" and d["params"]["prompts"] == "person. bag."
    assert ann.ANNOTATORS["perception"] is PerceptionAnnotator
