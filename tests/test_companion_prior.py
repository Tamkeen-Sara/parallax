"""The companion prior (Task 2.11): edges from walking together, the bounded bonus, and its guards."""

import numpy as np

from parallax.core.config import ReIDConfig
from parallax.core.schemas import IdentityVerdictKind, Tracklet
from parallax.modules.base import TrackletData
from parallax.modules.reid.companion import make_trace, shared_walking_seconds
from parallax.modules.reid.gait import HeuristicGait
from parallax.modules.reid.gallery import Gallery

DAY = 86400.0
E = np.eye(5, dtype=np.float32)


def walker(tid, cam, t0, dur, app, x0=0.0, y=200.0, speed=60.0, rel=0.9):
    """A tracklet of a person walking right at `speed` pixels per second, 150 pixels tall."""
    ts = [t0 + k * 0.5 for k in range(int(dur / 0.5) + 1)]
    boxes = [[x0 + speed * (t - t0) - 25, y - 75, x0 + speed * (t - t0) + 25, y + 75] for t in ts]
    rec = Tracklet(tracklet_id=tid, camera_id=cam, local_track_id=1, start_ts=ts[0], end_ts=ts[-1], n_frames=len(ts))
    a = np.asarray(app, np.float32)
    return TrackletData(rec, [], a / np.linalg.norm(a), None, 0.0, rel, [], boxes, ts)


def gallery(**over):
    cfg = ReIDConfig(**{"companion_prior": True, **over})
    return Gallery(cfg, HeuristicGait(), {"tau_accept": 0.7, "tau_reject": 0.5, "margin_ambiguous": 0.05, "camera_norm_lambda": 0.0})


def enrol(g, name_vec, day):
    t = walker(f"enrol{len(g.ids)}:1:0", "c9", day * DAY, 5, name_vec, x0=-400)
    ident = g.new_identity(t.record.start_ts)
    g.absorb(ident, t, t.appearance, str(day), None)
    return ident


def decide(g, t, learn_edges=True):
    v = g.assign([(t, t.appearance)])[0]
    if learn_edges:
        g.note_decision(t, v)
    return v


def together_day(g, day, a, b, tag):
    """A and B walk side by side for ten seconds on a day, both recognised confidently."""
    ta = walker(f"c1:{tag}a:0", "c1", day * DAY + 1000, 10, E[0], x0=0, y=200)
    tb = walker(f"c1:{tag}b:0", "c1", day * DAY + 1000, 10, E[1], x0=40, y=215)
    va, vb = g.assign([(ta, ta.appearance), (tb, tb.appearance)])
    assert va.global_id == a.gid and vb.global_id == b.gid
    g.note_decision(ta, va)
    g.note_decision(tb, vb)


def build(days_b=(1, 2, 3), days_c=(4, 5, 6), **over):
    g = gallery(**over)
    a, b, c = enrol(g, E[0], 0), enrol(g, E[1], 0), enrol(g, E[2], 0)
    for d in days_b:
        together_day(g, d, a, b, f"d{d}")
    for d in days_c:
        ta = walker(f"c1:d{d}a:0", "c1", d * DAY + 1000, 10, E[0], x0=0, y=200)
        tc = walker(f"c1:d{d}c:0", "c1", d * DAY + 1000, 10, E[2], x0=40, y=215)
        va, vc = g.assign([(ta, ta.appearance), (tc, tc.appearance)])
        g.note_decision(ta, va)
        g.note_decision(tc, vc)
    return g, a, b, c


def degraded(app_b, sim, base):
    """An appearance vector with a given cosine to b's profile and nothing in common with the others."""
    return np.asarray(app_b * sim + E[3] * np.sqrt(1 - sim**2), np.float32)


def day7(g, sim, x_offset=40.0, with_anchor=True, speed=60.0):
    anchor = walker("c1:d7a:0", "c1", 7 * DAY + 1000, 10, E[0], x0=0, y=200)
    x = walker("c1:d7x:0", "c1", 7 * DAY + 1000, 10, degraded(E[1], sim, None), x0=x_offset, y=215, speed=speed)
    return g.assign([(anchor, anchor.appearance), (x, x.appearance)]), x


def test_walking_together_needs_closeness_and_similar_motion():
    cfg = ReIDConfig()
    a = make_trace("a", "A", "c1", 0, 10, *(lambda t: (t.boxes, t.timestamps))(walker("a", "c1", 0, 10, E[0])))
    near = walker("b", "c1", 0, 10, E[1], x0=40, y=215)
    far = walker("b", "c1", 0, 10, E[1], x0=900, y=215)
    opposite = walker("b", "c1", 0, 10, E[1], x0=40, y=215, speed=-60.0)
    assert shared_walking_seconds(a, make_trace("b", "B", "c1", 0, 10, near.boxes, near.timestamps), cfg) >= 9.9
    assert shared_walking_seconds(a, make_trace("b", "B", "c1", 0, 10, far.boxes, far.timestamps), cfg) == 0.0
    assert shared_walking_seconds(a, make_trace("b", "B", "c1", 0, 10, opposite.boxes, opposite.timestamps), cfg) == 0.0


def test_an_edge_needs_two_distinct_days():
    g, a, b, _ = build(days_b=(1,), days_c=())
    assert not g.companions.strength(a.gid, b.gid, 7 * DAY)["counts"]
    together_day(g, 2, a, b, "again")
    st = g.companions.strength(a.gid, b.gid, 7 * DAY)
    assert st["counts"] and st["days"] == 2


def test_the_prior_lifts_an_ambiguous_companion_and_marks_it():
    g, a, b, c = build()
    vs, x = day7(g, sim=0.67)  # just under tau_accept 0.7, within one bonus step of it
    v = vs[1]
    assert v.verdict == IdentityVerdictKind.known and v.global_id == b.gid
    assert v.companion_supported and v.reason == "companion supported match"
    assert v.reliability < 0.9 * 0.7  # lower than the tracklet's own reliability
    assert v.companion["anchor_global_id"] == a.gid and v.companion["bonus"] <= 0.05 + 1e-9


def test_without_the_prior_the_same_tracklet_stays_ambiguous():
    g, *_ = build(companion_prior=False)
    vs, _ = day7(g, sim=0.67)
    assert vs[1].verdict == IdentityVerdictKind.ambiguous and not vs[1].companion_supported


def test_the_bonus_is_capped_and_cannot_rescue_a_poor_match():
    g, *_ = build()
    vs, _ = day7(g, sim=0.58)  # more than one step below the accept threshold
    assert vs[1].verdict == IdentityVerdictKind.ambiguous


def test_the_prior_never_creates_an_identity():
    g, *_ = build()
    n = len(g.ids)
    vs, _ = day7(g, sim=0.3)  # matches nobody: a newcomer beside A
    assert vs[1].verdict == IdentityVerdictKind.unknown and not vs[1].companion_supported
    assert len(g.ids) == n


def test_a_stranger_who_is_not_walking_with_the_anchor_gets_no_bonus():
    g, *_ = build()
    vs, _ = day7(g, sim=0.67, x_offset=900.0)
    assert vs[1].verdict == IdentityVerdictKind.ambiguous


def test_old_edges_decay_away():
    g, a, b, _ = build(companion_half_life_days=1.0)
    assert not g.companions.strength(a.gid, b.gid, 40 * DAY)["counts"]


def test_a_verdict_that_used_the_prior_never_feeds_the_prior():
    g, a, b, c = build()
    before = dict(g.companions.edges[tuple(sorted((a.gid, b.gid)))].seconds)
    vs, x = day7(g, sim=0.67)
    g.note_decision(x, vs[1])
    after = g.companions.edges[tuple(sorted((a.gid, b.gid)))].seconds
    assert after == before


def test_a_companion_supported_verdict_does_not_change_the_profile():
    g, a, b, c = build()
    vs, x = day7(g, sim=0.67)
    outfit = g.ids[b.gid].outfits[0].vec.copy()
    g.absorb(g.ids[b.gid], x, x.appearance, "d7", None, learn=not vs[1].companion_supported)
    assert np.allclose(g.ids[b.gid].outfits[0].vec, outfit)


def test_an_identity_taken_by_another_tracklet_is_not_offered():
    g, a, b, c = build()
    anchor = walker("c1:d7a:0", "c1", 7 * DAY + 1000, 10, E[0], x0=0, y=200)
    x = walker("c1:d7x:0", "c1", 7 * DAY + 1000, 10, degraded(E[1], 0.67, None), x0=40, y=215)
    other = walker("c2:d7b:0", "c2", 7 * DAY + 1000, 10, E[1], x0=0, y=200)  # B clearly seen elsewhere
    vs = g.assign([(anchor, anchor.appearance), (x, x.appearance), (other, other.appearance)])
    assert vs[2].global_id == b.gid and not (vs[1].global_id == b.gid)


def test_merging_identities_carries_edges_over():
    g, a, b, c = build()
    g._merge(g.ids[b.gid], g.ids[c.gid])
    st = g.companions.strength(a.gid, b.gid, 7 * DAY)
    assert st["days"] >= 5


def test_forgetting_an_identity_drops_its_edges():
    g, a, b, c = build()
    assert g.companions.forget(a.gid) == 2
    assert not g.companions.strength(a.gid, b.gid, 7 * DAY)["counts"]
