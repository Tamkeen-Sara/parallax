"""The face channel of Module 2 (task M1): collected per tracklet, scored beside appearance and gait,
learned into the identity profile, kept across a restart, and off until a site turns it on."""

import numpy as np

from parallax.core.config import ReIDConfig
from parallax.core.schemas import BBox, IdentityVerdictKind, Observation, Tracklet
from parallax.modules.base import FrameContext, TrackletData
from parallax.modules.reid.gait import HeuristicGait, build_gait
from parallax.modules.reid.gallery import Gallery, Identity
from parallax.modules.reid.module import frame_faces
from parallax.modules.reid.tracklets import TrackletBuilder


def unit(v):
    v = np.asarray(v, np.float32)
    return v / np.linalg.norm(v)


FACE_A = unit([1, 0, 0, 0, 0, 0])
FACE_B = unit([0, 1, 0, 0, 0, 0])


def make(tid, t0, app, face=None, face_rel=1.0):
    rec = Tracklet(tracklet_id=tid, camera_id="c1", local_track_id=1, start_ts=t0, end_ts=t0 + 5, n_frames=20)
    return TrackletData(rec, [], unit(app), None, 0.0, 1.0, [], [], [], face=face, face_reliability=face_rel if face is not None else 0.0)


def gallery(**over):
    return Gallery(ReIDConfig(**over), HeuristicGait(), {"tau_accept": 0.7, "tau_reject": 0.5, "margin_ambiguous": 0.05, "camera_norm_lambda": 0.0})


def enrol(g, t):
    ident = g.new_identity(t.record.start_ts)
    g.absorb(ident, t, t.appearance, "d1", None)
    return ident


def test_the_face_channel_is_off_by_default():
    g = gallery()
    ident = enrol(g, make("a", 0, [1, 0, 0, 0], face=FACE_A))
    sc = g.score(make("b", 100, [1, 0, 0, 0], face=FACE_B), unit([1, 0, 0, 0]), ident)
    assert sc.channels.face is not None and sc.channels.face_weight == 0.0 and sc.channels.route == "appearance"


def test_a_matching_face_carries_a_person_whose_clothes_changed():
    g = gallery(face_weight_max=3.0)
    ident = enrol(g, make("a", 0, [1, 0, 0, 0], face=FACE_A))
    # New clothes: the appearance barely matches, the face does.
    t = make("b", 3600 * 30, [0.3, 0.95, 0, 0], face=FACE_A)
    sc = g.score(t, t.appearance, ident)
    assert sc.channels.route == "face-led" and sc.channels.face == np.float32(1.0)
    assert sc.score > 0.7
    v = g.assign([(t, t.appearance)])[0]
    assert v.verdict == IdentityVerdictKind.known and v.global_id == ident.gid


def test_a_different_face_holds_back_a_lookalike():
    g = gallery(face_weight_max=3.0)
    ident = enrol(g, make("a", 0, [1, 0, 0, 0], face=FACE_A))
    t = make("b", 100, [0.98, 0.1, 0, 0], face=FACE_B)
    assert g.score(t, t.appearance, ident).score < 0.5
    assert g.assign([(t, t.appearance)])[0].verdict != IdentityVerdictKind.known


def test_the_face_profile_is_learned_and_survives_a_restart():
    g = gallery(face_weight_max=1.0)
    ident = enrol(g, make("a", 0, [1, 0, 0, 0], face=FACE_A))
    g.absorb(ident, make("b", 50, [1, 0, 0, 0], face=unit([1, 0.2, 0, 0, 0, 0])), unit([1, 0, 0, 0]), "d1", None)
    assert ident.face_count == 2 and abs(float(np.linalg.norm(ident.face)) - 1.0) < 1e-5
    doc = ident.to_doc()
    assert doc["has_face"]
    back = Identity.from_doc(doc)
    assert back.face_count == 2 and np.allclose(back.face, ident.face, atol=1e-4)


def _obs(t: float, frame: int) -> Observation:
    return Observation(camera_id="cam01", frame_idx=frame, ts=t, local_track_id=7, bbox=BBox(x1=10, y1=10, x2=60, y2=170), score=0.9)


def test_the_tracklet_keeps_only_clear_faces_and_needs_enough_of_them():
    b = TrackletBuilder(ReIDConfig(face_min_count=2, face_min_score=0.8), build_gait(None), 5)
    emb = np.ones((1, 8), np.float32) / np.sqrt(8)
    crop = np.zeros((32, 16, 3), np.uint8)
    faces = [(FACE_A, 0.95), (FACE_B, 0.5), None, (FACE_A, 0.9)] + [None] * 6
    for i, f in enumerate(faces):
        b.update([_obs(1000.0 + i / 5, i)], [crop], emb, [f])
    td = b.finalize(b.flush()[0])
    assert np.allclose(td.face, FACE_A) and 0 < td.face_reliability <= 1
    assert td.record.attributes["faces_seen"] == 2

    b = TrackletBuilder(ReIDConfig(face_min_count=2), build_gait(None), 5)
    for i in range(10):
        b.update([_obs(1000.0 + i / 5, i)], [crop], emb, [(FACE_A, 0.95)] if i == 0 else None)
    td = b.finalize(b.flush()[0])
    assert td.face is None and td.face_reliability == 0.0


def test_the_frame_face_records_are_matched_to_their_people():
    persons = [_obs(0, 0), _obs(0, 0)]
    fc = FrameContext("cam01", 0, 0.0, np.zeros((4, 4, 3), np.uint8), persons, [],
                      channels={"face": {"rows": [1], "vecs": np.stack([FACE_B * 3]).astype(np.float16), "scores": [0.9]}})
    got = frame_faces(fc)
    assert got[0] is None and np.allclose(got[1][0], FACE_B, atol=1e-3) and got[1][1] == 0.9
    assert frame_faces(FrameContext("cam01", 0, 0.0, fc.image, persons, [])) is None
