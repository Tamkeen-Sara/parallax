"""Unit tests for Module 2 scoring, joint assignment, open-set enrolment and bounded profiles."""

import numpy as np

from parallax.core.config import ReIDConfig
from parallax.core.schemas import IdentityVerdictKind, Tracklet
from parallax.modules.base import TrackletData
from parallax.modules.reid.gait import HeuristicGait
from parallax.modules.reid.gallery import Gallery, count_visits
from parallax.modules.reid.calibrate import calibrate


def unit(v):
    v = np.asarray(v, np.float32)
    return v / np.linalg.norm(v)


def make(tid, cam, t0, t1, app, gait=None, gt=None, rel=1.0, grel=1.0):
    rec = Tracklet(tracklet_id=tid, camera_id=cam, local_track_id=1, start_ts=t0, end_ts=t1, n_frames=20, gt_identity=gt)
    return TrackletData(rec, [], unit(app), None if gait is None else np.asarray(gait, np.float32), grel if gait is not None else 0.0, rel, [], [], [])


def gallery(**over):
    cfg = ReIDConfig(**over)
    return Gallery(cfg, HeuristicGait(), {"tau_accept": 0.7, "tau_reject": 0.5, "margin_ambiguous": 0.05, "camera_norm_lambda": 0.0})


def enrol(g, t):
    v = g.assign([(t, t.appearance)])[0]
    assert v.verdict == IdentityVerdictKind.unknown
    ident = g.new_identity(t.record.start_ts)
    g.absorb(ident, t, t.appearance, "d1", None)
    return ident


GAIT_A = [0.47, 0.30, 0.85, 0.20, 0.10, 0.10]
GAIT_B = [0.56, 0.24, 1.25, 0.30, 0.04, 0.12]


def test_open_set_first_sighting_is_unknown_then_known():
    g = gallery()
    a = enrol(g, make("c1:1:0", "c1", 0, 5, [1, 0, 0, 0]))
    v = g.assign([(make("c2:1:0", "c2", 10, 15, [0.95, 0.1, 0, 0]), unit([0.95, 0.1, 0, 0]))])[0]
    assert v.verdict == IdentityVerdictKind.known and v.global_id == a.gid


def test_people_seen_together_never_share_an_identity():
    g = gallery()
    enrol(g, make("c1:1:0", "c1", 0, 5, [1, 0, 0, 0]))
    # Two people in view at the same time on camera 2, both resembling the enrolled person.
    t1 = make("c2:1:0", "c2", 10, 15, [0.98, 0.05, 0, 0])
    t2 = make("c2:2:0", "c2", 11, 16, [0.97, 0.0, 0.1, 0])
    vs = g.assign([(t1, t1.appearance), (t2, t2.appearance)])
    known = [v for v in vs if v.verdict == IdentityVerdictKind.known]
    assert len(known) == 1


def test_identity_cannot_be_in_two_cameras_at_once():
    g = gallery()
    a = enrol(g, make("c1:1:0", "c1", 0, 20, [1, 0, 0, 0]))
    v = g.assign([(make("c2:1:0", "c2", 5, 10, [1, 0, 0, 0]), unit([1, 0, 0, 0]))])[0]
    assert v.global_id != a.gid


def test_overlapping_cameras_can_show_one_person_at_once():
    g = gallery(overlap_groups=[["c1", "c2"]])
    a = enrol(g, make("c1:1:0", "c1", 0, 20, [1, 0, 0, 0]))
    v = g.assign([(make("c2:1:0", "c2", 5, 10, [1, 0, 0, 0]), unit([1, 0, 0, 0]))])[0]
    assert v.verdict == IdentityVerdictKind.known and v.global_id == a.gid
    # A camera outside the group still rules the match out.
    v = g.assign([(make("c3:1:0", "c3", 5, 10, [1, 0, 0, 0]), unit([1, 0, 0, 0]))])[0]
    assert v.global_id != a.gid


def test_simultaneous_tracklets_on_overlapping_cameras_are_decided_in_turn():
    g = gallery(overlap_groups=[["c1", "c2"]])
    t1 = make("c1:1:0", "c1", 0, 10, [1, 0, 0, 0])
    t2 = make("c2:1:0", "c2", 2, 12, [1, 0, 0, 0])
    same_cam = make("c1:2:0", "c1", 3, 9, [0, 1, 0, 0])
    comps = g.components([(t1, t1.appearance), (t2, t2.appearance), (same_cam, same_cam.appearance)])
    # Two people on one camera are decided jointly; the overlapping camera's copy comes after.
    assert sorted(map(sorted, comps)) == [[0, 2], [1]]


def test_a_match_needing_a_faster_move_between_zones_is_ruled_out():
    g = gallery(zones={"office": ["c1"], "walkway": ["c4"]}, zone_transit_seconds=300)
    a = enrol(g, make("c1:1:0", "c1", 0, 20, [1, 0, 0, 0]))
    soon = make("c4:1:0", "c4", 120, 130, [1, 0, 0, 0])
    assert g.assign([(soon, soon.appearance)])[0].global_id != a.gid
    later = make("c4:2:0", "c4", 400, 410, [1, 0, 0, 0])
    v = g.assign([(later, later.appearance)])[0]
    assert v.verdict == IdentityVerdictKind.known and v.global_id == a.gid


def test_gait_carries_cross_day_match_after_clothing_change():
    g = gallery()
    a = enrol(g, make("d1", "c1", 0, 5, [1, 0, 0, 0], GAIT_A))
    enrol(g, make("d1b", "c1", 6, 11, [0, 1, 0, 0], GAIT_B))
    day2 = 86400 + 100
    t = make("d2", "c1", day2, day2 + 5, [0, 0, 1, 0], GAIT_A)  # new clothes, same walk
    v = g.assign([(t, t.appearance)])[0]
    assert v.channels.route == "gait-led"
    assert v.verdict == IdentityVerdictKind.known and v.global_id == a.gid


def test_abstains_when_no_channel_is_reliable():
    g = gallery()
    enrol(g, make("x", "c1", 0, 5, [1, 0, 0, 0]))
    t = make("y", "c2", 10, 15, [1, 0, 0, 0], rel=0.0)
    v = g.assign([(t, t.appearance)])[0]
    assert v.verdict == IdentityVerdictKind.ambiguous and v.global_id is None


def add_direct(g, t):
    ident = g.new_identity(t.record.start_ts)
    g.absorb(ident, t, t.appearance, "d1", None)
    return ident


def test_contested_match_is_ambiguous_not_forced():
    g = gallery()
    add_direct(g, make("a", "c1", 0, 5, [1, 0.02, 0, 0]))
    add_direct(g, make("b", "c1", 6, 11, [1, -0.02, 0, 0]))
    t = make("q", "c2", 20, 25, [1, 0, 0, 0])
    v = g.assign([(t, t.appearance)])[0]
    assert v.verdict == IdentityVerdictKind.ambiguous


def test_profiles_stay_bounded():
    g = gallery(max_outfits=2, outfit_merge_sim=0.99)
    ident = enrol(g, make("o0", "c1", 0, 1, [1, 0, 0, 0]))
    for i, vec in enumerate([[0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]], start=1):
        g.absorb(ident, make(f"o{i}", "c1", 10 * i, 10 * i + 1, vec), unit(vec), "d1", None)
    assert len(ident.outfits) == 2
    assert np.allclose(ident.outfits[-1].vec, unit([0, 0, 0, 1]))


def test_calibration_orders_thresholds():
    g = gallery()
    ts = []
    rng = np.random.default_rng(0)
    for k in range(6):
        base = np.zeros(8)
        base[k] = 1
        for j in range(3):
            t0 = 100 * (k * 3 + j)
            ts.append(make(f"{k}-{j}", f"c{j}", t0, t0 + 5, base + rng.normal(0, 0.15, 8), gt=f"p{k}"))
    cal = calibrate(g, ts)
    assert cal["tau_reject"] <= cal["tau_accept"]
    assert cal["far_at_accept"] <= 0.05


def test_a_glimpse_that_matches_is_left_ambiguous_until_it_has_enough_frames():
    g = gallery(min_known_frames=15)
    a = enrol(g, make("c1:1:0", "c1", 0, 5, [1, 0, 0, 0]))
    glimpse = make("c2:1:0", "c2", 10, 11, [0.95, 0.1, 0, 0])
    glimpse.record.n_frames = 7
    v = g.assign([(glimpse, glimpse.appearance)])[0]
    assert v.verdict == IdentityVerdictKind.ambiguous and v.global_id is None
    assert "too little evidence (7 frames, 15 needed)" in v.reason
    stay = make("c2:2:0", "c2", 20, 26, [0.95, 0.1, 0, 0])
    assert g.assign([(stay, stay.appearance)])[0].global_id == a.gid


def test_a_weak_sighting_that_matches_by_chance_is_left_ambiguous_not_known():
    # D-27's P279 case: a near-empty sighting (low reliability) can still clear tau_accept with a
    # clean margin against the wrong identity. A reliability floor catches what a frame-count
    # floor alone does not.
    g = gallery(min_known_reliability=0.6)
    a = enrol(g, make("c1:1:0", "c1", 0, 5, [1, 0, 0, 0]))
    weak = make("c2:1:0", "c2", 10, 15, [0.95, 0.1, 0, 0], rel=0.4)
    v = g.assign([(weak, weak.appearance)])[0]
    assert v.verdict == IdentityVerdictKind.ambiguous and v.global_id is None
    assert "too little reliable evidence" in v.reason
    # The same sighting, with the floor off (the default), is still accepted as known.
    g2 = gallery()
    a2 = enrol(g2, make("c1:1:0", "c1", 0, 5, [1, 0, 0, 0]))
    weak2 = make("c2:1:0", "c2", 10, 15, [0.95, 0.1, 0, 0], rel=0.4)
    v2 = g2.assign([(weak2, weak2.appearance)])[0]
    assert v2.verdict == IdentityVerdictKind.known and v2.global_id == a2.gid


def test_a_higher_cost_of_a_wrong_id_never_accepts_more_wrong_ids_in_calibration():
    rng = np.random.default_rng(3)
    shared = rng.normal(0, 1, 8)
    ts = []
    for k in range(6):
        base = shared + np.eye(8)[k] * 0.9  # people who look alike, so the threshold matters
        for j in range(3):
            t0 = 100 * (k * 3 + j)
            ts.append(make(f"{k}-{j}", f"c{j}", t0, t0 + 5, base + rng.normal(0, 0.35, 8), gt=f"p{k}"))
    lenient = calibrate(gallery(calibration_wrong_cost=1.0), ts)
    strict = calibrate(gallery(calibration_wrong_cost=8.0), ts)
    assert strict["replay_wrong"] <= lenient["replay_wrong"]
    assert strict["tau_accept"] >= lenient["tau_accept"]


def test_count_visits_merges_chunks_of_one_stay_but_not_a_camera_change_or_a_long_gap():
    # Three tracklets of one long stay on the same camera, cut by the tracker, are one visit.
    chunked_stay = [(0, 30, "c1"), (30, 60, "c1"), (60, 90, "c1")]
    assert count_visits(chunked_stay, gap_s=10) == 1
    # A camera change starts a new visit even with no gap at all.
    camera_change = [(0, 30, "c1"), (30, 60, "c2")]
    assert count_visits(camera_change, gap_s=10) == 2
    # A gap longer than the threshold on the same camera is a second visit, a shorter one is not.
    short_gap = [(0, 30, "c1"), (35, 60, "c1")]
    long_gap = [(0, 30, "c1"), (45, 60, "c1")]
    assert count_visits(short_gap, gap_s=10) == 1
    assert count_visits(long_gap, gap_s=10) == 2
    assert count_visits([], gap_s=10) == 0
