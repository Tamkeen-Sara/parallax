"""Offline consolidation: ambiguous tracklets join clear identities, split identities merge."""

import numpy as np

from parallax.core.config import ReIDConfig
from parallax.modules.reid.consolidate import Seen, assign_unassigned, find_merges
from parallax.modules.reid.gait import HeuristicGait
from parallax.modules.reid.gallery import Gallery


def unit(v):
    v = np.asarray(v, np.float32)
    return v / np.linalg.norm(v)


def gallery_with(intervals, **cfg):
    g = Gallery(ReIDConfig(**cfg), HeuristicGait(), {"tau_accept": 0.7, "tau_reject": 0.4})
    for gid, ivs in intervals.items():
        ident = g.new_identity(ivs[0][0], gid)
        ident.intervals = list(ivs)
    return g


def test_an_ambiguous_tracklet_joins_the_clearly_closest_identity():
    g = gallery_with({"P1": [(0, 10, "c1")], "P2": [(0, 10, "c2")]})
    seen = {
        "a": Seen(unit([1, 0, 0]), "c1", 0, 10, "P1"),
        "b": Seen(unit([0, 1, 0]), "c2", 0, 10, "P2"),
        "x": Seen(unit([0.95, 0.1, 0]), "c3", 100, 110, None),
        "y": Seen(unit([0.6, 0.6, 0.5]), "c3", 200, 210, None),  # between the two: stays unassigned
    }
    out = assign_unassigned(g, seen, accept=0.7, margin=0.05)
    assert [(t, gid) for t, gid, _ in out] == [("x", "P1")]


def test_an_identity_seen_elsewhere_at_the_same_time_is_never_chosen():
    g = gallery_with({"P1": [(100, 120, "c1")]})
    seen = {"a": Seen(unit([1, 0, 0]), "c1", 100, 120, "P1"), "x": Seen(unit([1, 0, 0]), "c2", 105, 115, None)}
    assert assign_unassigned(g, seen, accept=0.7, margin=0.05) == []


def test_split_identities_merge_only_without_conflict():
    g = gallery_with({"P1": [(0, 10, "c1")], "P2": [(50, 60, "c2")], "P3": [(5, 8, "c2")]})
    seen = {
        "a": Seen(unit([1, 0, 0]), "c1", 0, 10, "P1"),
        "b": Seen(unit([0.98, 0.05, 0]), "c2", 50, 60, "P2"),
        "c": Seen(unit([0.99, 0.0, 0.05]), "c2", 5, 8, "P3"),  # same look, but in view at the same time as P1
    }
    merges = find_merges(g, seen, merge=0.9)
    assert [(a, b) for a, b, _ in merges] == [("P1", "P2")]
