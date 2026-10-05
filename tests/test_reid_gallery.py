"""Unit tests for Module 2 scoring, joint assignment, open-set enrolment and bounded profiles."""

import numpy as np

from parallax.core.config import ReIDConfig
from parallax.core.schemas import IdentityVerdictKind, Tracklet
from parallax.modules.base import TrackletData
from parallax.modules.reid.gait import HeuristicGait
from parallax.modules.reid.gallery import Gallery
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
