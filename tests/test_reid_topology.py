"""Camera topology in Module 2: impossible moves between cameras are ruled out, a move across a
direct link inside its window is helped, and nothing changes until a site gives links."""

from parallax.core.schemas import IdentityVerdictKind
from parallax.modules.reid.topology import Topology

from tests.test_reid_seat_prior import SEAT_A, enrol, gallery, make

LINKS = [["cr01", "ug01", 3, 120], ["cr03", "ug01", 3, 120]]
LATER = [0.8, 0.6, 0.0]


def test_shortest_paths_and_the_indirect_floor():
    topo = Topology(LINKS, indirect_min_s=60)
    assert topo.linked("ug01", "cr01") and not topo.linked("cr01", "cr03")
    assert topo.shortest[("cr01", "cr03")] == 60
    assert topo.too_fast("cr01", "cr03", 30) and not topo.too_fast("cr01", "cr03", 90)
    assert topo.too_fast("cr01", "ug01", 1) and not topo.too_fast("cr01", "ug01", 5)
    # A camera outside the topology is never constrained by it.
    assert not topo.too_fast("cr01", "cr09", 0.5)


def test_the_topology_is_off_by_default():
    g = gallery()
    ident = enrol(g, make("a", 0, [1, 0, 0], SEAT_A))
    assert g.feasible(ident, "cr03", 25, 40)


def test_a_classroom_to_classroom_hop_faster_than_the_path_is_ruled_out():
    g = gallery(topology_links=LINKS, topology_indirect_min_seconds=60)
    ident = enrol(g, make("a", 0, [1, 0, 0], SEAT_A))  # cr01, ends at 20 s
    assert not g.feasible(ident, "cr03", 40, 60)
    assert g.feasible(ident, "cr03", 100, 120)
    t = make("b", 40, [1, 0, 0], SEAT_A, cam="cr03")
    assert g.assign([(t, t.appearance)])[0].verdict == IdentityVerdictKind.unknown


def test_leaving_a_classroom_for_the_corridor_is_matched_at_a_looser_score():
    off = gallery(topology_links=LINKS)
    enrol(off, make("a", 0, [1, 0, 0], SEAT_A))
    t = make("b", 26, LATER, SEAT_A, cam="ug01")
    assert off.assign([(t, t.appearance)])[0].verdict == IdentityVerdictKind.unknown
    on = gallery(cal={"topology_links": LINKS, "topology_bonus": 0.1})
    ident = enrol(on, make("a", 0, [1, 0, 0], SEAT_A))
    v = on.assign([(t, t.appearance)])[0]
    assert v.verdict == IdentityVerdictKind.known and v.global_id == ident.gid and v.channels.route.endswith("+transit")
    # Outside the window (too late) there is no bonus.
    late = make("c", 400, LATER, SEAT_A, cam="ug01")
    assert on.transit_bonus(late, ident, 0.8) == 0.0


def test_tracklet_ids_stay_unique_when_frame_numbers_restart():
    """A corridor recorded as short clips restarts its frame numbers, so camera, track and start
    frame can repeat; a repeated id made a chunk its own parent and froze Module 2."""
    from parallax.core.config import ReIDConfig
    from parallax.core.schemas import BBox, Observation
    from parallax.modules.reid.gait import HeuristicGait
    from parallax.modules.reid.tracklets import TrackletBuilder

    b = TrackletBuilder(ReIDConfig(), HeuristicGait(), 2.0)
    o = Observation(camera_id="ug01", frame_idx=19, ts=0.0, local_track_id=7, bbox=BBox(x1=0, y1=0, x2=10, y2=30), score=0.9)
    first = b._new_segment(o)
    again = b._new_segment(o, prev_tracklet=first.tracklet_id)
    assert again.tracklet_id != first.tracklet_id and again.prev_tracklet == first.tracklet_id


def test_a_person_still_in_view_elsewhere_cannot_be_matched():
    g = gallery(topology_links=LINKS, topology_bonus=0.1)
    ident = enrol(g, make("a", 0, [1, 0, 0], SEAT_A))
    t = make("b", 26, [1, 0, 0], SEAT_A, cam="ug01")
    assert g.feasible(ident, "ug01", 26, 46)
    # The seated student's next chunk is open on cr01 from 20 s to now.
    g.in_view = {ident.gid: [("cr01", 20.5, 60.0)]}
    assert not g.feasible(ident, "ug01", 26, 46)
    assert g.assign([(t, t.appearance)])[0].global_id != ident.gid
