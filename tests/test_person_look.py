"""The live hover card describes a person in the ground truth's own words (attire and behaviour)."""
from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from parallax.analytics import campus, look
from parallax.api.app import create_app
from parallax.core.config import Settings
from parallax.core.context import Context


def _ctx(tmp_path) -> Context:
    s = Settings(site="look_test", data_class="campus", strict_models=False,
                 store={"url": f"sqlite:///{tmp_path}/p.db", "evidence_dir": str(tmp_path / "e"),
                        "eventlog_path": str(tmp_path / "l.jsonl"), "artifacts_dir": str(tmp_path / "a")})
    return Context.from_settings(s)


def _tracklet(ctx, tid, start, end, attributes):
    ctx.store.put("tracklet", tid, {"tracklet_id": tid, "camera_id": "cam_a", "start_ts": start, "end_ts": end, "global_id": "P1",
                                    "verdict": "known", "attributes": attributes}, camera_id="cam_a", ts=start, global_id="P1")


def test_the_attribute_model_fills_what_it_can_and_the_labeller_wins_where_it_names_the_garment(tmp_path):
    ctx = _ctx(tmp_path)
    _tracklet(ctx, "t1", 1000.0, 1100.0, {
        "crop_quality": 0.6, "faces_seen": 3,
        "appearance_terms": {"upper": [["white", 0.7]], "lower": [["black", 0.2]]},
        "pedestrian": {"Trousers": 0.9, "LongCoat": 0.1, "Hat": 0.05, "Backpack": 0.8, "HandBag": 0.1, "ShoulderBag": 0.1},
    })
    d = look.person_look(ctx, "P1")
    assert d["attire"] == {"upper_colour": {"value": "white", "source": "attribute model"},
                           "lower_type": {"value": "trousers", "source": "attribute model"}}
    assert d["carried"] == ["backpack"] and d["behaviour"] is None
    assert "crop_quality" not in str(d) and "faces_seen" not in str(d)

    campus.record_behaviour(ctx, "cam_a", 1090.0, "P1", "student", "sitting", "using_phone", objects=["laptop"],
                            attire={"upper_type": "kameez", "lower_type": "shalwar", "head_covering": "cannot_see"})
    d = look.person_look(ctx, "P1")
    assert d["attire"]["upper_type"] == {"value": "kameez", "source": "behaviour labeller"}
    assert d["attire"]["lower_type"]["value"] == "shalwar"
    assert "head_covering" not in d["attire"]  # "cannot see" says nothing, so it is not shown
    assert d["behaviour"]["activity"] == "using_phone" and d["carried"] == ["backpack", "laptop"]

    body = TestClient(create_app(ctx, start_live=False)).get("/api/identities/P1/look").json()
    assert body["phone_share_last_hour"] == 1.0 and body["attire"]["upper_colour"]["value"] == "white"


def test_attire_outside_the_ground_truth_vocabulary_is_refused(tmp_path):
    ctx = _ctx(tmp_path)
    with pytest.raises(campus.RecordError):
        campus.record_behaviour(ctx, "cam_a", 1.0, "P1", "student", "sitting", attire={"upper_type": "toga"})
    with pytest.raises(campus.RecordError):
        campus.record_behaviour(ctx, "cam_a", 1.0, "P1", "student", "sitting", attire={"mood": "happy"})
