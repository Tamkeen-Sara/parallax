"""Behaviour records labelled by the vision model: the answer is held to the label vocabulary, each
tracked person at a sampled moment gets one record under their pseudonymous key, a resumed run does
not label anyone twice, and a campus site refuses a model host outside the lab network. No model or
footage is involved; the model is a stand-in that returns fixed answers."""

from __future__ import annotations

import numpy as np
import pytest

from parallax.analytics import behaviour_vlm as bv
from parallax.analytics import campus
from parallax.core.config import Settings
from parallax.core.context import Context


def _ctx(tmp_path) -> Context:
    s = Settings(site="campus_test", data_class="campus", strict_models=False,
                 store={"url": f"sqlite:///{tmp_path}/p.db", "evidence_dir": str(tmp_path / "e"),
                        "eventlog_path": str(tmp_path / "l.jsonl"), "artifacts_dir": str(tmp_path / "a")})
    return Context.from_settings(s)


def test_answers_outside_the_vocabulary_fall_back_to_safe_defaults():
    lab = bv.parse_labels('<think>hmm</think> {"role": "student", "posture": "sitting", "activity": "using phone", "objects": ["laptop", "phone"]}')
    assert lab == {"role": "student", "posture": "sitting", "activity": "using_phone", "teacher_activity": "none", "objects": ["laptop"], "attire": {}}
    odd = bv.parse_labels('{"role": "principal", "posture": "flying", "activity": "sleeping", "teacher_activity": "writing_on_board"}')
    assert odd["role"] == "student" and odd["posture"] == "sitting" and odd["activity"] == "none"
    assert odd["teacher_activity"] == "none", "only a teacher carries a teacher activity"
    teacher = bv.parse_labels('{"role": "teacher", "posture": "standing", "activity": "using_phone", "teacher_activity": "writing_on_board"}')
    assert teacher["teacher_activity"] == "writing_on_board" and teacher["activity"] == "none"
    with pytest.raises(bv.LabelError):
        bv.parse_labels("I cannot tell.")


class FixedModel:
    model = "stand-in"

    def __init__(self):
        self.calls = 0

    def label(self, crop):
        self.calls += 1
        return bv.parse_labels('{"role": "student", "posture": "sitting", "activity": "using_phone", "objects": ["bag"]}')


def test_each_tracked_person_gets_one_record_and_a_resumed_run_labels_nobody_twice(tmp_path):
    ctx = _ctx(tmp_path)
    for tid, gid, box in (("cam_a:1:0", "P1", [10, 10, 60, 120]), ("cam_a:2:0", None, [100, 10, 150, 120])):
        ctx.store.put("tracklet", tid, {"tracklet_id": tid, "camera_id": "cam_a", "start_ts": 1000.0, "end_ts": 1300.0, "global_id": gid},
                      camera_id="cam_a", ts=1000.0, global_id=gid)
        ctx.store.put("track_boxes", tid, {"tracklet_id": tid, "camera_id": "cam_a", "ts": [1000.0 + k for k in range(0, 301, 2)],
                                           "boxes": [box] * 151}, camera_id="cam_a", ts=1000.0)
    frame = np.zeros((240, 320, 3), np.uint8)
    model = FixedModel()
    counts = bv.label_range(ctx, ["cam_a"], 1000.0, 1240.0, 120.0, lambda cam, ts: (frame, 1.0), model)
    assert counts["labelled"] == 6 and counts["failed"] == 0  # two people at three moments
    rows = ctx.store.query("behaviour", limit=100)
    assert {r["person"] for r in rows} == {"P1", "tracklet:cam_a:2:0"}
    assert all(r["producer"] == "model" and r["activity"] == "using_phone" for r in rows)
    again = bv.label_range(ctx, ["cam_a"], 1000.0, 1240.0, 120.0, lambda cam, ts: (frame, 1.0), model)
    assert again["labelled"] == 0 and again["skipped_done"] == 6 and model.calls == 6
    # The records feed the class analytics' vocabulary checks without error.
    campus.record_behaviour(ctx, "cam_a", 1000.0, "P1", **{k: v for k, v in bv.parse_labels('{"role": "teacher"}').items()})


def test_a_campus_site_refuses_a_model_host_outside_the_lab_network():
    with pytest.raises(Exception):
        bv.VlmLabeller("https://api.example.com/v1", "m", "campus")


def test_attire_is_read_in_the_ground_truth_vocabulary_and_anything_else_is_left_out():
    lab = bv.parse_labels('{"role": "student", "posture": "sitting", "activity": "writing", "upper_type": "kameez", '
                          '"upper_colour": "White", "lower_type": "shalwar", "outer_layer": "dupatta", "head_covering": "hijab", '
                          '"face_covering": "none", "lower_colour": "sparkly"}')
    assert lab["attire"] == {"upper_type": "kameez", "upper_colour": "white", "lower_type": "shalwar", "outer_layer": "dupatta",
                             "head_covering": "hijab", "face_covering": "none"}


class StandingModel:
    """Every crop is a standing person the crop calls a teacher, as the model did on campus; the
    scene question names box ``pick`` (0 for none)."""

    model = "stand-in"

    def __init__(self, pick: str):
        self.pick, self.scenes = pick, []

    def label(self, crop):
        return bv.parse_labels('{"role": "teacher", "posture": "standing", "teacher_activity": "explaining"}')

    def teacher_in_scene(self, frame, boxes):
        self.scenes.append(len(boxes))
        return bv.parse_teacher('{"teacher": %s}' % self.pick, len(boxes))


def _two_standing(tmp_path):
    ctx = _ctx(tmp_path)
    for tid, gid, box in (("cam_a:1:0", "P1", [10, 10, 60, 120]), ("cam_a:2:0", "P2", [100, 10, 150, 120])):
        ctx.store.put("tracklet", tid, {"tracklet_id": tid, "camera_id": "cam_a", "start_ts": 1000.0, "end_ts": 1100.0, "global_id": gid},
                      camera_id="cam_a", ts=1000.0, global_id=gid)
        ctx.store.put("track_boxes", tid, {"tracklet_id": tid, "camera_id": "cam_a", "ts": [1000.0 + k for k in range(0, 101, 2)],
                                           "boxes": [box] * 51}, camera_id="cam_a", ts=1000.0)
    return ctx


def test_the_whole_frame_decides_who_is_the_teacher_and_other_standing_people_are_students(tmp_path):
    ctx = _two_standing(tmp_path)
    model = StandingModel("2")
    frame = np.zeros((240, 320, 3), np.uint8)
    counts = bv.label_range(ctx, ["cam_a"], 1000.0, 1000.0, 120.0, lambda cam, ts: (frame, 1.0), model)
    roles = {r["person"]: (r["role"], r["teacher_activity"], r["role_by"]) for r in ctx.store.query("behaviour", limit=10)}
    assert model.scenes == [2] and counts["teachers"] == 1
    assert roles == {"P1": ("student", "none", "scene"), "P2": ("teacher", "explaining", "scene")}


def test_when_the_scene_names_nobody_no_one_is_a_teacher_and_a_confused_answer_names_nobody(tmp_path):
    ctx = _two_standing(tmp_path)
    frame = np.zeros((240, 320, 3), np.uint8)
    bv.label_range(ctx, ["cam_a"], 1000.0, 1000.0, 120.0, lambda cam, ts: (frame, 1.0), StandingModel("0"))
    assert {r["role"] for r in ctx.store.query("behaviour", limit=10)} == {"student"}
    assert bv.parse_teacher('{"teacher": 7}', 2) == -1
    with pytest.raises(bv.LabelError):
        bv.parse_teacher("the man at the front", 2)
    assert bv.mark_boxes(np.zeros((1440, 2560, 3), np.uint8), [[0, 0, 100, 200]]).shape[1] == bv.SCENE_WIDTH
