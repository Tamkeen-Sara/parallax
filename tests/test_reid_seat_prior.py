"""The seat prior of Module 2: a seated person whose track broke is matched back to the identity
last seen in the same place on the same camera, and the prior stays off until a site turns it on."""

import numpy as np

from parallax.core.config import ReIDConfig
from parallax.core.schemas import IdentityVerdictKind, Tracklet
from parallax.modules.base import TrackletData
from parallax.modules.reid.gait import HeuristicGait
from parallax.modules.reid.gallery import Gallery, Identity

SEAT_A = [100.0, 100.0, 200.0, 300.0]
SEAT_B = [400.0, 100.0, 500.0, 300.0]
CAL = {"tau_accept": 0.85, "tau_reject": 0.83, "margin_ambiguous": 0.05, "camera_norm_lambda": 0.0}


def unit(v):
    v = np.asarray(v, np.float32)
    return v / np.linalg.norm(v)


def make(tid, t0, app, box, cam="cr01", dur=20.0):
    rec = Tracklet(tracklet_id=tid, camera_id=cam, local_track_id=1, start_ts=t0, end_ts=t0 + dur, n_frames=40)
    boxes = [list(box)] * 10
    return TrackletData(rec, [], unit(app), None, 0.0, 1.0, [], boxes, [t0 + i for i in range(10)])


def gallery(cal=None, **over):
    return Gallery(ReIDConfig(**over), HeuristicGait(), {**CAL, **(cal or {})})


def enrol(g, t):
    ident = g.new_identity(t.record.start_ts)
    g.absorb(ident, t, t.appearance, "d1", None)
    return ident


# Cosine 0.8 with [1, 0, 0]: below the reject threshold of 0.83 on appearance alone.
LATER = [0.8, 0.6, 0.0]


def test_the_seat_prior_is_off_by_default():
    g = gallery()
    enrol(g, make("a", 0, [1, 0, 0], SEAT_A))
    v = g.assign([(t := make("b", 100, LATER, SEAT_A), t.appearance)])[0]
    assert v.verdict == IdentityVerdictKind.unknown


def test_a_broken_track_in_the_same_seat_keeps_its_id():
    g = gallery(seat_prior_bonus=0.1)
    ident = enrol(g, make("a", 0, [1, 0, 0], SEAT_A))
    t = make("b", 100, LATER, SEAT_A)
    v = g.assign([(t, t.appearance)])[0]
    assert v.verdict == IdentityVerdictKind.known and v.global_id == ident.gid
    assert v.channels.route.endswith("+seat")


def test_the_calibration_file_can_turn_the_prior_on():
    g = gallery(cal={"seat_prior_bonus": 0.1, "seat_prior_cameras": ["cr01"]})
    ident = enrol(g, make("a", 0, [1, 0, 0], SEAT_A))
    t = make("b", 100, LATER, SEAT_A)
    assert g.assign([(t, t.appearance)])[0].global_id == ident.gid


def test_another_seat_a_long_gap_another_camera_or_a_stranger_get_no_bonus():
    g = gallery(seat_prior_bonus=0.1, seat_prior_gap_seconds=600, seat_prior_cameras=["cr01", "cr03"])
    ident = enrol(g, make("a", 0, [1, 0, 0], SEAT_A))
    assert g.seat_bonus(make("b", 100, LATER, SEAT_B), ident, 0.8) == 0.0
    assert g.seat_bonus(make("c", 2000, LATER, SEAT_A), ident, 0.8) == 0.0
    assert g.seat_bonus(make("d", 100, LATER, SEAT_A, cam="ug01"), ident, 0.8) == 0.0
    # A stranger in the same seat: the raw score is below the floor, so the seat alone never matches.
    assert g.seat_bonus(make("e", 100, [0, 1, 0], SEAT_A), ident, 0.2) == 0.0
    assert g.seat_bonus(make("f", 100, LATER, SEAT_A), ident, 0.8) == 0.1


def test_the_seat_prior_never_overrides_a_time_conflict():
    g = gallery(seat_prior_bonus=0.2)
    enrol(g, make("a", 0, [1, 0, 0], SEAT_A))
    # Overlaps the identity's own sighting in time on the same camera, so it cannot be that person.
    t = make("b", 5, [1, 0, 0], SEAT_A)
    assert g.assign([(t, t.appearance)])[0].verdict == IdentityVerdictKind.unknown


def test_seats_survive_a_restart_and_a_merge():
    g = gallery(seat_prior_bonus=0.1)
    a = enrol(g, make("a", 0, [1, 0, 0], SEAT_A))
    b = enrol(g, make("b", 100, [1, 0, 0], SEAT_B, cam="cr03"))
    back = Identity.from_doc(a.to_doc())
    assert back.seats["cr01"][1] == SEAT_A
    g._merge(a, b)
    assert set(a.seats) == {"cr01", "cr03"}


def test_a_short_glimpse_that_matches_nobody_enrols_no_new_id_when_the_site_asks():
    off = gallery()
    t = make("a", 0, [1, 0, 0], SEAT_A, dur=4.0)
    assert off.assign([(t, t.appearance)])[0].verdict == IdentityVerdictKind.unknown
    on = gallery(enrol_min_seconds=10.0, enrol_min_cameras=["cr01"])
    v = on.assign([(t, t.appearance)])[0]
    assert v.verdict == IdentityVerdictKind.ambiguous and "too short" in v.reason
    # A long tracklet, or one on a camera the rule does not cover, still enrols.
    long_t = make("b", 0, [1, 0, 0], SEAT_A, dur=30.0)
    assert on.assign([(long_t, long_t.appearance)])[0].verdict == IdentityVerdictKind.unknown
    corridor = make("c", 0, [1, 0, 0], SEAT_A, cam="ug01", dur=4.0)
    assert on.assign([(corridor, corridor.appearance)])[0].verdict == IdentityVerdictKind.unknown
