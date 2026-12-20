"""Phase A P3: camera to camera transit times are learned from tracks and used by Module 2 as a
feasibility prior."""

from __future__ import annotations

import json

import pytest
from typer.testing import CliRunner

from parallax.cli.main import app
from parallax.core.config import ReIDConfig, Settings
from parallax.core.context import Context
from parallax.modules.reid.gait import build_gait
from parallax.modules.reid.gallery import Gallery, Identity
from parallax.spatial import transitions as tr


def _t(tid, gid, cam, a, b, verdict="known", gt=None):
    return {"tracklet_id": tid, "global_id": gid, "camera_id": cam, "start_ts": a, "end_ts": b, "verdict": verdict, "gt_identity": gt}


TRACKS = [
    _t("a1", "P1", "A", 0, 10), _t("a2", "P1", "B", 40, 50),            # A to B in 30 s
    _t("b1", "P2", "A", 100, 110), _t("b2", "P2", "B", 142, 150),      # 32 s
    _t("c1", "P3", "A", 200, 210), _t("c2", "P3", "B", 245, 260),      # 35 s
    _t("c3", "P3", "C", 2000, 2010),                                    # 1740 s later: not a direct walk
    _t("d1", "P4", "B", 300, 310), _t("d2", "P4", "A", 330, 340),      # one move B to A
    _t("e1", "P5", "A", 400, 410), _t("e2", "P5", "B", 412, 420, verdict="ambiguous"),  # an undecided sighting is not evidence
    _t("f1", "P6", "A", 500, 510), _t("f2", "P6", "A", 520, 530),      # same camera: no move
]


def test_direct_moves_are_counted_per_directed_pair():
    table = tr.learn(TRACKS, min_moves=3)
    pairs = {(r["from_camera"], r["to_camera"]): r for r in table["pairs"]}
    assert set(pairs) == {("A", "B"), ("B", "A")}
    ab = pairs[("A", "B")]
    assert ab["moves"] == 3 and ab["min_s"] == 30 and ab["median_s"] == 32 and ab["floor_s"] == pytest.approx(30.2)
    assert pairs[("B", "A")]["floor_s"] is None  # one move is not enough to forbid anything
    assert table["moves"] == 4


def test_ground_truth_identities_can_be_used_instead():
    gt = [{**t, "gt_identity": "X", "global_id": None} for t in TRACKS[:2]]
    assert tr.learn(gt, key="gt_identity", min_moves=1)["pairs"][0]["floor_s"] == 30.0


def test_the_prior_forbids_only_moves_faster_than_the_floor_less_the_slack(tmp_path):
    path = tr.save(tr.learn(TRACKS, min_moves=3), tmp_path / "t.json")
    prior = tr.TransitPrior.load(str(path), slack_s=2.0)
    assert prior.impossible("A", "B", 20.0) and not prior.impossible("A", "B", 29.0)
    assert not prior.impossible("B", "A", 1.0) and not prior.impossible("A", "C", 1.0)
    assert tr.TransitPrior.load(str(tmp_path / "missing.json")) is None


def test_module_two_treats_a_too_fast_crossing_as_infeasible(tmp_path):
    g = Gallery(ReIDConfig(), build_gait(None))
    ident = Identity(gid="P1", created_ts=0.0, intervals=[(0.0, 10.0, "A")])
    assert g.feasible(ident, "B", 15.0, 20.0)  # no prior yet
    g.transit = tr.TransitPrior({("A", "B"): 30.0, ("B", "A"): 30.0}, slack_s=2.0)
    assert not g.feasible(ident, "B", 15.0, 20.0)
    assert g.feasible(ident, "B", 40.0, 50.0)
    # A sighting on B that ends 5 s before the identity appears on A is too fast the other way.
    assert not g.feasible(ident, "B", -20.0, -5.0)
    assert g.feasible(ident, "C", 11.0, 12.0)


def test_the_cli_learns_from_a_store_and_module_two_logs_the_floors(tmp_path):
    s = Settings(site="t", data_class="public", strict_models=False, spatial={"transitions_file": str(tmp_path / "tr.json")},
                 store={"url": f"sqlite:///{tmp_path}/p.db", "evidence_dir": str(tmp_path / "e"),
                        "eventlog_path": str(tmp_path / "l.jsonl"), "artifacts_dir": str(tmp_path / "a")})
    site = tmp_path / "site.yaml"
    site.write_text(json.dumps(s.model_dump(mode="json")))
    ctx = Context.from_settings(s)
    for t in TRACKS:
        ctx.store.put("tracklet", t["tracklet_id"], t, camera_id=t["camera_id"], ts=t["start_ts"], global_id=t["global_id"], status=t["verdict"])
    res = CliRunner().invoke(app, ["spatial", "transitions", "--site", str(site)])
    assert res.exit_code == 0, res.output
    assert "4 moves over 2 camera pairs" in res.output and "1 pairs have a floor" in res.output
    held = CliRunner().invoke(app, ["spatial", "transitions", "--site", str(site), "--ts-to", "120", "--out", str(tmp_path / "h.json")])
    # Only P1 completes a move before 120 s; P2 arrives on B at 142 s.
    assert held.exit_code == 0 and json.loads((tmp_path / "h.json").read_text())["moves"] == 1

    from parallax.modules.reid.module import ReIDModule

    m = ReIDModule()
    m.load(Context.from_settings(s))
    assert m.gallery.transit is not None and m.gallery.transit.floors == {("A", "B"): pytest.approx(30.2)}
    logged = [r for r in m.ctx.log.records(kind="reid_transit_prior")]
    assert logged and logged[-1]["payload"]["pairs"] == 1 and len(logged[-1]["payload"]["sha1"]) == 16


def test_a_restart_restores_the_full_interval_history_not_just_the_last_200(tmp_path):
    """D-15: ``Identity.to_doc`` keeps only the most recent 200 intervals, to bound the stored
    document's size. The feasibility gate needs every sighting, so a restart that trusted only
    the document's list would stop protecting an identity's older sightings once it passed 200.
    """
    s = Settings(site="t", data_class="public", strict_models=False,
                 spatial={"transitions_file": str(tmp_path / "tr.json"), "transition_slack_s": 2.0},
                 store={"url": f"sqlite:///{tmp_path}/p.db", "evidence_dir": str(tmp_path / "e"),
                        "eventlog_path": str(tmp_path / "l.jsonl"), "artifacts_dir": str(tmp_path / "a")})
    tr.save(tr.learn(TRACKS, min_moves=3), tmp_path / "tr.json")
    ctx = Context.from_settings(s)

    # An early sighting on camera B, then 250 later ones on camera A, for the same identity.
    # ``Identity.to_doc``'s own [-200:] cap would drop this early one from the stored document.
    early = _t("old-b", "P9", "B", 0.0, 5.0)
    later = [_t(f"a{i}", "P9", "A", 1000.0 + i * 10, 1005.0 + i * 10) for i in range(250)]
    all_tracklets = [early] + later
    for t in all_tracklets:
        ctx.store.put("tracklet", t["tracklet_id"], t, camera_id=t["camera_id"], ts=t["start_ts"], global_id=t["global_id"], status=t["verdict"])
    capped = [(t["start_ts"], t["end_ts"], t["camera_id"]) for t in all_tracklets[-200:]]
    ctx.store.put("identity", "P9", {"global_id": "P9", "provisional": False, "created_ts": 0.0, "outfit_vectors": [], "outfit_meta": [], "intervals": capped}, global_id="P9", status="confirmed")

    from parallax.modules.reid.module import ReIDModule

    m = ReIDModule()
    m.load(ctx)
    ident = m.gallery.ids["P9"]
    assert len(ident.intervals) == 251, "the restored identity must carry every tracklet, not only the document's capped 200"
    assert (0.0, 5.0, "B") in ident.intervals
    # A new sighting on B straight after the identity's existing B interval is a same-camera
    # continuation: no transit check applies, so this only exercises that the interval is there.
    m.gallery.transit = tr.TransitPrior({("A", "B"): 30.0, ("B", "A"): 30.0}, slack_s=2.0)
    # A sighting on A that starts 3 s after the identity left B at ts 5.0 is far too fast for a
    # real walk between rooms; feasible() must reject it, which needs the early B interval.
    assert not m.gallery.feasible(ident, "A", 8.0, 9.0)
