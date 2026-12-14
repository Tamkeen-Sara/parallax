"""Phase A P2: the public analytics, computed from a small store with known answers."""

from __future__ import annotations

import json
from datetime import datetime
from zoneinfo import ZoneInfo

import pytest
from fastapi.testclient import TestClient

from parallax.analytics.public import CATALOGUE, clip_name, compute, load_truth
from parallax.api.app import create_app
from parallax.core.config import Settings
from parallax.core.context import Context

# A site file writes times without a zone; they are read on the site's clock, whatever the machine's.
STARTS = datetime(2018, 3, 7, 11, 5, 0)
T0 = STARTS.replace(tzinfo=ZoneInfo("Asia/Karachi"))
CLIP_A = "2018-03-07.11-05-00.11-10-00.admin.G326"
CLIP_B = "2018-03-07.11-05-00.11-10-00.school.G421"


def _ctx(tmp_path, truth: bool = True, zones=None) -> Context:
    folder = tmp_path / "truth"
    folder.mkdir(parents=True)
    acts = [
        {"clip": CLIP_A, "camera": "G326", "activity": "person_opens_facility_door", "start_frame": 300, "end_frame": 360, "actors": [1, 2]},
        {"clip": CLIP_A, "camera": "G326", "activity": "person_enters_scene_through_structure", "start_frame": 900, "end_frame": 990, "actors": [3]},
        {"clip": CLIP_B, "camera": "G421", "activity": "person_opens_facility_door", "start_frame": 30, "end_frame": 90, "actors": [7]},
        {"clip": "2018-03-07.11-05-00.11-10-00.bus.G999", "camera": "G999", "activity": "vehicle_turns_left", "start_frame": 0, "end_frame": 9, "actors": [1]},
    ]
    (folder / "activities.jsonl").write_text("\n".join(json.dumps(a) for a in acts))
    cams = [{"camera_id": "G326", "name": "G326", "site": "meva_a", "source": f"data/meva_a/proxy/{CLIP_A}.r13.mp4", "start_time": STARTS.isoformat()},
            {"camera_id": "G421", "name": "G421", "site": "meva_a", "source": f"data/meva_a/proxy/{CLIP_B}.r13.mp4", "start_time": STARTS.isoformat()}]
    s = Settings(site="meva_a", data_class="public", strict_models=False, cameras=cams, reid={"zones": zones or {}},
                 analytics={"truth_dir": str(folder) if truth else None},
                 store={"url": f"sqlite:///{tmp_path}/p.db", "evidence_dir": str(tmp_path / "e"),
                        "eventlog_path": str(tmp_path / "l.jsonl"), "artifacts_dir": str(tmp_path / "a")})
    return Context.from_settings(s)


def _track(ctx, tid, cam, a, b, gid=None, verdict="known"):
    t0 = T0.timestamp()
    doc = {"tracklet_id": tid, "camera_id": cam, "local_track_id": 1, "start_ts": t0 + a, "end_ts": t0 + b, "n_frames": 10,
           "global_id": gid, "verdict": verdict}
    ctx.store.put("tracklet", tid, doc, camera_id=cam, ts=doc["start_ts"], global_id=gid, status=verdict)


def _people(ctx):
    _track(ctx, "t1", "G326", 0, 100, "P1")
    _track(ctx, "t2", "G421", 160, 200, "P1")
    _track(ctx, "t3", "G326", 10, 30, "P2")
    _track(ctx, "t4", "G326", 50, 70, "P2")  # the same person again 20 s later: one visit
    _track(ctx, "t5", "G421", 400, 420, None, "unknown")
    _track(ctx, "t6", "G421", 500, 520, None, "ambiguous")


def test_clip_name_matches_originals_and_proxies():
    assert clip_name(f"data/meva_a/proxy/{CLIP_A}.r13.mp4") == CLIP_A
    assert clip_name(f"/kaggle/input/meva/{CLIP_A}.r13.avi") == CLIP_A


def test_occupancy_counts_people_once_per_bin_and_checks_the_label_lower_bound(tmp_path):
    ctx = _ctx(tmp_path)
    _people(ctx)
    # Two more labelled people, each at the same moment as one already labelled.
    with (tmp_path / "truth" / "activities.jsonl").open("a") as f:
        f.write("\n" + json.dumps({"clip": CLIP_A, "camera": "G326", "activity": "person_talks", "start_frame": 920, "end_frame": 1000, "actors": [4]}))
        f.write("\n" + json.dumps({"clip": CLIP_B, "camera": "G421", "activity": "person_talks", "start_frame": 40, "end_frame": 80, "actors": [8]}))
    r = compute(ctx, "occupancy", bin_s=300)
    first = {(x["camera_id"], x["bin_start"]): x["people"] for x in r["rows"]}
    b0 = (T0.timestamp() // 300) * 300
    assert first[("G326", b0)] == 2  # P1 and P2, not three tracklets
    assert r["source"] == CATALOGUE["occupancy"]["source"] and r["ground_truth"]
    assert r["peak_hours"][0]["hour"] == 11
    # No camera was processed yet, so no clip can be checked.
    assert r["truth_check"]["clips_checked"] == 0 and r["truth_check"]["clips_not_replayed"] == 2
    t0 = T0.timestamp()
    for cam in ("G326", "G421"):
        ctx.store.put("activity", f"w-{cam}", {"camera_id": cam, "window_start": t0}, camera_id=cam, ts=t0)
    r = compute(ctx, "occupancy", bin_s=300)
    check = {c["clip"]: c for c in r["truth_check"]["clips"]}
    # Clip A: actors 3 and 4 overlap, so at least two people; the two actor door activity may name the
    # door and is not counted. Two people were seen. Clip B: actors 7 and 8 overlap, one person seen.
    assert check[CLIP_A]["labelled_lower_bound"] == 2 and check[CLIP_A]["below_lower_bound"] is False
    assert check[CLIP_B]["labelled_lower_bound"] == 2 and check[CLIP_B]["measured_people"] == 1 and check[CLIP_B]["below_lower_bound"] is True
    assert r["truth_check"]["clips_below_lower_bound"] == 1 and r["truth_check"]["clips_not_replayed"] == 0


def test_the_lower_bound_counts_people_at_one_moment_not_track_ids():
    from parallax.analytics.public import labelled_lower_bound

    acts = [{"activity": "person_walks", "start_frame": 0, "end_frame": 10, "actors": [1]},
            {"activity": "person_walks", "start_frame": 20, "end_frame": 30, "actors": [2]},  # maybe person 1 again
            {"activity": "person_walks", "start_frame": 25, "end_frame": 40, "actors": [3]},
            {"activity": "vehicle_turns_left", "start_frame": 25, "end_frame": 30, "actors": [9]},
            {"activity": "person_loads_vehicle", "start_frame": 25, "end_frame": 30, "actors": [4, 9]}]
    assert labelled_lower_bound(acts) == 2


def test_flows_follow_one_identity_across_cameras(tmp_path):
    ctx = _ctx(tmp_path)
    _people(ctx)
    rows = compute(ctx, "flows")["rows"]
    assert rows == [{"from_camera": "G326", "to_camera": "G421", "moves": 1, "people": 1, "median_transit_s": 60.0, "min_transit_s": 60.0}]


def test_dwell_merges_close_sightings_and_uses_zones(tmp_path):
    ctx = _ctx(tmp_path)
    _people(ctx)
    by_zone = {r["zone"]: r for r in compute(ctx, "dwell")["rows"]}
    # G326: P1 for 100 s and P2 for one visit from 10 to 70 s.
    assert by_zone["G326"]["visits"] == 2 and by_zone["G326"]["max_s"] == 100.0 and by_zone["G326"]["median_s"] == 80.0
    zoned = _ctx(tmp_path / "z", zones={"campus": ["G326", "G421"]})
    _people(zoned)
    r = compute(zoned, "dwell")
    assert r["zones_from"] == "reid.zones"
    # P1 leaves G326 at 100 s and appears on G421 at 160 s: 60 s apart, so one visit of 200 s.
    assert r["rows"][0]["zone"] == "campus" and r["rows"][0]["max_s"] == 200.0


def test_activity_counts_sit_beside_the_labels(tmp_path):
    ctx = _ctx(tmp_path)
    _people(ctx)
    t0 = T0.timestamp()
    ctx.store.put("event", "e1", {"event_id": "e1", "kind": "fall", "camera_id": "G421", "ts_start": t0 + 5}, camera_id="G421", ts=t0 + 5)
    r = compute(ctx, "activity_counts")
    assert r["rows"] == [{"camera_id": "G421", "kind": "fall", "count": 1}]
    labelled = {(x["camera_id"], x["activity"]): x["count"] for x in r["labelled"]}
    # The clip of an unknown camera is not on this site and is left out.
    assert labelled == {("G326", "person_enters_scene_through_structure"): 1, ("G326", "person_opens_facility_door"): 1,
                        ("G421", "person_opens_facility_door"): 1}
    assert r["matched_note"]
    assert compute(_ctx(tmp_path / "n", truth=False), "activity_counts", 0.0, 1.0)["labelled"] is None


def test_unknown_rate_counts_decided_tracklets(tmp_path):
    ctx = _ctx(tmp_path)
    _people(ctx)
    r = compute(ctx, "unknown_rate")
    assert r["site"]["known"] == 4 and r["site"]["unknown"] == 1 and r["site"]["ambiguous"] == 1
    assert r["site"]["unknown_rate"] == pytest.approx(1 / 6)
    empty = compute(_ctx(tmp_path / "e"), "unknown_rate", 0.0, 10.0)
    assert empty["site"]["unknown_rate"] is None and empty["site"]["unknown_rate_note"]


def test_camera_health_reads_windows_drops_and_health_alerts(tmp_path):
    ctx = _ctx(tmp_path)
    _people(ctx)
    t0 = T0.timestamp()
    ctx.store.put("activity", "a1", {"camera_id": "G326", "window_start": t0}, camera_id="G326", ts=t0)
    ctx.log.append("feed_dropped", "live", {"camera_id": "G421", "reason": "cannot open"})
    ctx.store.put("alert", "al1", {"alert_id": "al1", "kind": "health", "camera_id": "G421", "ts": t0 + 1, "facts": {"type": "frozen"}},
                  camera_id="G421", ts=t0 + 1)
    rows = {r["camera_id"]: r for r in compute(ctx, "camera_health")["rows"]}
    assert rows["G326"]["windows"] == 1 and rows["G326"]["observed_s"] == ctx.settings.activity.window_seconds
    assert rows["G421"]["feeds_dropped"] == 1 and rows["G421"]["health_alerts"] == {"frozen": 1}


def test_truth_is_placed_on_the_site_clock(tmp_path):
    truth = load_truth(_ctx(tmp_path).settings)
    door = next(a for a in truth if a["camera_id"] == "G326" and a["start_frame"] == 300)
    assert door["ts_start"] == pytest.approx(T0.timestamp() + 10.0)


def test_api_lists_and_computes_every_analytic(tmp_path):
    ctx = _ctx(tmp_path)
    _people(ctx)
    client = TestClient(create_app(ctx, start_live=False))
    cat = client.get("/api/analytics").json()
    assert [a["name"] for a in cat["analytics"] if a["set"] == "public"] == list(CATALOGUE) and cat["has_truth"] is True
    for name in CATALOGUE:
        body = client.get(f"/api/analytics/{name}").json()
        assert body["analytic"] == name and body["source"] and body["ground_truth"] and body["site_id"] == "meva_a"
    assert client.get("/api/analytics/nothing").status_code == 404
    assert client.get("/api/analytics/occupancy", params={"ts_from": 10, "ts_to": 5}).status_code == 400
    assert client.get("/api/analytics/occupancy", params={"bin_s": 1}).status_code == 400


def test_ground_truth_wording_follows_the_site(tmp_path):
    """Site A names the MEVA truth; a site without truth files (site B) never mentions MEVA, and no
    sentence starts with a bare None, which the page audit counts as a placeholder."""
    from parallax.analytics import public

    with_truth, without = _ctx(tmp_path / "a"), _ctx(tmp_path / "b", truth=False)
    for name in public.CATALOGUE:
        a, b = public.ground_truth(with_truth, name), public.ground_truth(without, name)
        assert not a.startswith("None") and not b.startswith("None")
        assert "MEVA" not in b and "MEVID" not in b
    assert "MEVA" in public.ground_truth(with_truth, "flows")
