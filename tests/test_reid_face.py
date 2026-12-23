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


def test_a_site_calibration_turns_the_face_channel_on():
    g = Gallery(ReIDConfig(), HeuristicGait(), {"tau_accept": 0.7, "tau_reject": 0.5, "face_weight_max": 2.0})
    assert g.face_weight_max == 2.0
    ident = enrol(g, make("a", 0, [1, 0, 0, 0], face=FACE_A))
    sc = g.score(make("b", 100, [1, 0, 0, 0], face=FACE_B), unit([1, 0, 0, 0]), ident)
    assert sc.channels.face_weight > 0.5 and sc.channels.route == "face-led"


def _labelled(tid, person, t0, app, face):
    rec = Tracklet(tracklet_id=tid, camera_id="c1", local_track_id=int(t0), start_ts=t0, end_ts=t0 + 5, n_frames=20, gt_identity=person)
    return TrackletData(rec, [], unit(app), None, 0.0, 1.0, [], [], [], face=face, face_reliability=1.0)


def test_calibration_chooses_a_face_weight_where_faces_tell_lookalikes_apart():
    from parallax.modules.reid.calibrate import calibrate

    rng = np.random.default_rng(0)
    tracklets = []
    # Ten people whose clothes look almost the same, each seen four times; only the face differs.
    for p in range(10):
        face = unit(rng.normal(size=16))
        for k in range(4):
            app = [1.0, 0.05 * rng.normal(), 0.05 * rng.normal(), 0.05 * rng.normal()]
            tracklets.append(_labelled(f"p{p}k{k}", f"P{p}", 100.0 * (4 * p + k), app, unit(face + 0.05 * rng.normal(size=16))))
    g = Gallery(ReIDConfig(), HeuristicGait(), {"tau_accept": 0.7, "tau_reject": 0.5, "margin_ambiguous": 0.05, "camera_norm_lambda": 0.0})
    cal = calibrate(g, tracklets)
    assert cal["face_weight_max"] > 0 and cal["face_tracklets"] == len(tracklets)
    assert cal["replay_correct"] > 0.5 and cal["replay_wrong"] < 0.2


def test_calibration_without_faces_keeps_the_configured_face_weight():
    from parallax.modules.reid.calibrate import calibrate

    rng = np.random.default_rng(1)
    tracklets = [_labelled(f"p{p}k{k}", f"P{p}", 100.0 * (4 * p + k), unit(np.eye(8)[p] + 0.05 * rng.normal(size=8)), None)
                 for p in range(8) for k in range(3)]
    g = Gallery(ReIDConfig(), HeuristicGait(), {"tau_accept": 0.7, "tau_reject": 0.5, "margin_ambiguous": 0.05, "camera_norm_lambda": 0.0})
    cal = calibrate(g, tracklets)
    assert cal["face_weight_max"] == 0.0 and cal["face_tracklets"] == 0


def test_a_face_augmented_cache_serves_its_faces_to_module_2(tmp_path):
    import pickle

    from parallax.perception.cache import CachedPerception, PerceptionCache
    from parallax.perception.video import Frame

    person = _obs(1000.0, 3).model_dump()
    frame = {"camera_id": "cam01", "frame_idx": 3, "src_frame_idx": 3, "ts": 1000.0, "shape": (480, 640), "persons": [person], "objects": [],
             "embs": np.zeros((1, 4), np.float16),
             "channels": {"face": {"rows": [0], "vecs": np.stack([FACE_A]).astype(np.float16), "boxes": [[20, 15, 40, 40]], "scores": [0.93]}}}
    path = tmp_path / "cache_face.pkl"
    with open(path, "wb") as fh:
        pickle.dump({"meta": {"embedder": "test", "timezone": "Asia/Karachi", "sample_fps": 5.0,
                              "channels": {"face": {"model": "yunet+sface", "every_s": 1.0}}}, "sessions": [[frame]]}, fh)
    res = CachedPerception(PerceptionCache(path))(Frame("cam01", 3, 1000.0, np.zeros((480, 640, 3), np.uint8), 5.0))
    fc = FrameContext("cam01", 3, 1000.0, np.zeros((480, 640, 3), np.uint8), res.persons, res.objects, channels=res.channels)
    got = frame_faces(fc)
    assert got is not None and np.allclose(got[0][0], FACE_A, atol=1e-3) and got[0][1] == 0.93


def test_two_lookalikes_with_different_faces_are_not_merged():
    from parallax.modules.reid.consolidate import Seen, find_merges

    for fw, merged in ((0.0, True), (1.0, False)):
        g = gallery(face_weight_max=fw)
        a = enrol(g, make("a", 0, [1, 0, 0, 0], face=FACE_A))
        b = enrol(g, make("b", 100, [1, 0, 0, 0], face=FACE_B))
        assert bool(g.merge_provisional()) == merged
        if not merged:
            seen = {"a": Seen(unit([1, 0, 0, 0]), "c1", 0, 5, a.gid), "b": Seen(unit([1, 0, 0, 0]), "c1", 100, 105, b.gid)}
            assert find_merges(g, seen, merge=0.8) == []


def test_the_frame_face_records_are_matched_to_their_people():
    persons = [_obs(0, 0), _obs(0, 0)]
    fc = FrameContext("cam01", 0, 0.0, np.zeros((4, 4, 3), np.uint8), persons, [],
                      channels={"face": {"rows": [1], "vecs": np.stack([FACE_B * 3]).astype(np.float16), "scores": [0.9]}})
    got = frame_faces(fc)
    assert got[0] is None and np.allclose(got[1][0], FACE_B, atol=1e-3) and got[1][1] == 0.9
    assert frame_faces(FrameContext("cam01", 0, 0.0, fc.image, persons, [])) is None


def test_the_face_veto_blocks_a_lookalike_match_without_scoring_the_face():
    cal = {"tau_accept": 0.7, "tau_reject": 0.5, "margin_ambiguous": 0.05, "camera_norm_lambda": 0.0, "face_weight_max": 0.0}
    for veto, known in ((False, True), (True, False)):
        g = Gallery(ReIDConfig(), HeuristicGait(), {**cal, "face_veto": veto})
        ident = enrol(g, make("a", 0, [1, 0, 0, 0], face=FACE_A))
        t = make("b", 100, [0.98, 0.1, 0, 0], face=FACE_B)
        v = g.assign([(t, t.appearance)])[0]
        assert (v.verdict == IdentityVerdictKind.known) == known
    # The same face, or a tracklet without a face, is matched on appearance as before.
    g = Gallery(ReIDConfig(), HeuristicGait(), {**cal, "face_veto": True})
    ident = enrol(g, make("a", 0, [1, 0, 0, 0], face=FACE_A))
    for t in (make("c", 100, [0.98, 0.1, 0, 0], face=FACE_A), make("d", 200, [0.98, 0.1, 0, 0])):
        v = g.assign([(t, t.appearance)])[0]
        assert v.verdict == IdentityVerdictKind.known and v.channels.face_weight == 0.0


def test_the_face_veto_keeps_lookalikes_apart_when_merging():
    from parallax.modules.reid.consolidate import Seen, find_merges

    g = Gallery(ReIDConfig(), HeuristicGait(), {"tau_accept": 0.7, "tau_reject": 0.5, "face_weight_max": 0.0, "face_veto": True})
    a = enrol(g, make("a", 0, [1, 0, 0, 0], face=FACE_A))
    b = enrol(g, make("b", 100, [1, 0, 0, 0], face=FACE_B))
    assert not g.merge_provisional()
    seen = {"a": Seen(unit([1, 0, 0, 0]), "c1", 0, 5, a.gid), "b": Seen(unit([1, 0, 0, 0]), "c1", 100, 105, b.gid)}
    assert find_merges(g, seen, merge=0.8) == []
