"""Choosing which frames of a tracklet to cut again at full size."""

from scripts.kaggle_fullres_crops import occlusion, pick_frames, recording_of


def test_occlusion_is_the_largest_share_covered_by_one_other_box():
    assert occlusion([0, 0, 100, 100], [[50, 0, 150, 100], [90, 0, 190, 100]]) == 0.5
    assert occlusion([0, 0, 100, 100], []) == 0.0


def test_frames_are_spread_over_the_stay_and_skip_crowded_ones():
    boxes = [[0, 0, 10, 100 + i] for i in range(20)]
    occl = [0.0] * 20
    occl[19] = 0.6  # the tallest box is half hidden by someone else
    strip, best = pick_frames(boxes, occl, n=4, max_occlusion=0.25)
    assert strip == [0, 6, 12, 18]
    assert best == 18


def test_a_tracklet_that_is_always_crowded_still_gets_pictures():
    strip, best = pick_frames([[0, 0, 10, 50]] * 3, [0.9] * 3, n=8)
    assert strip == [0, 1, 2] and best == 0


def test_a_time_maps_to_the_recording_that_covers_it():
    recs = [{"camera_id": "G1", "start_ts": 0.0, "end_ts": 300.0}, {"camera_id": "G1", "start_ts": 300.0, "end_ts": 600.0}]
    assert recording_of(recs, "G1", 450.0) is recs[1]
    assert recording_of(recs, "G2", 450.0) is None
    assert recording_of(recs, "G1", 900.0) is None
