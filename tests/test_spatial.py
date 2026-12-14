"""Phase A P3: camera models, ground paths and the trajectory API, on a synthetic camera with known
answers and on the six real site A models."""

from __future__ import annotations

from datetime import datetime

import numpy as np
import pytest
from fastapi.testclient import TestClient

from parallax.api.app import create_app
from parallax.core.config import Settings, load_settings
from parallax.core.context import Context
from parallax.spatial.ground import CameraModel, CameraModelError, enu_from_latlon, foot_points, latlon_from_enu
from parallax.spatial.trajectory import SpatialSite, identity_path

T0 = datetime(2018, 3, 7, 11, 5, 0).timestamp()


def _krtd(tmp_path, name="cam.krtd", height=6.0, distortion="0.05 0 0 0 0") -> str:
    """A camera 6 m up at (0, -20), looking north and down 30 degrees."""
    tilt = np.radians(30)
    # Camera axes in the site frame: x east, y down the image, z forward.
    fwd = np.array([0.0, np.cos(tilt), -np.sin(tilt)])
    right = np.array([1.0, 0.0, 0.0])
    down = np.cross(fwd, right)
    R = np.stack([right, down, fwd])
    C = np.array([0.0, -20.0, height])
    T = -R @ C
    rows = ["1000 0 960", "0 1000 540", "0 0 1", "", *[" ".join(f"{v:.12f}" for v in r) for r in R], "", " ".join(f"{v:.12f}" for v in T), "", distortion]
    p = tmp_path / name
    p.write_text("\n".join(rows) + "\n")
    return str(p)


def test_a_ground_point_survives_projection_and_back(tmp_path):
    m = CameraModel.from_krtd(_krtd(tmp_path))
    pts = np.array([[0.0, 0.0, 0.0], [3.0, 5.0, 0.0], [-4.0, -8.0, 0.0]])
    px = m.project(pts)
    back = m.ground_points(px)
    assert np.allclose(back, pts[:, :2], atol=1e-3)
    assert np.allclose(m.centre, [0.0, -20.0, 6.0])


def test_rays_above_the_horizon_or_too_far_give_no_ground_point(tmp_path):
    m = CameraModel.from_krtd(_krtd(tmp_path))
    # The top row of this image still looks 1.6 degrees below the horizon; 300 pixels above it looks 10 degrees above.
    sky = m.ground_points(np.array([[960.0, -300.0]]))
    assert np.isnan(sky).all()
    near_horizon = m.project(np.array([[0.0, 400.0, 0.0]]))
    assert np.isnan(m.ground_points(near_horizon, max_range_m=250.0)).all()
    assert not np.isnan(m.ground_points(near_horizon, max_range_m=1000.0)).any()


def test_a_broken_model_is_refused(tmp_path):
    bad = tmp_path / "bad.krtd"
    bad.write_text("1 0 0\n0 1 0\n0 0 1\n2 0 0\n0 2 0\n0 0 2\n0 0 0\n")
    with pytest.raises(CameraModelError, match="not a rotation"):
        CameraModel.from_krtd(bad)
    short = tmp_path / "short.krtd"
    short.write_text("1 0 0\n")
    with pytest.raises(CameraModelError, match="seven"):
        CameraModel.from_krtd(short)


def test_latitude_and_longitude_round_trip_in_metres():
    lat0, lon0 = 39.04977294, -85.52924953
    e, n = enu_from_latlon(39.0505, -85.5282, lat0, lon0)
    assert 80 < e < 95 and 75 < n < 85
    lat, lon = latlon_from_enu(e, n, lat0, lon0)
    assert lat == pytest.approx(39.0505, abs=1e-9) and lon == pytest.approx(-85.5282, abs=1e-9)


def test_the_foot_point_is_the_bottom_centre_of_the_box():
    assert foot_points([[100, 50, 140, 250]]).tolist() == [[120.0, 250.0]]


def _ctx(tmp_path) -> Context:
    cams = [{"camera_id": c, "name": c, "site": "meva_a", "source": f"{c}.mp4", "start_time": "2018-03-07T11:05:00"} for c in ("A", "B")]
    s = Settings(site="meva_a", data_class="public", strict_models=False, cameras=cams,
                 spatial={"camera_models": {"A": _krtd(tmp_path)}, "origin_lat": 39.04977294, "origin_lon": -85.52924953, "path_step_s": 1.0},
                 store={"url": f"sqlite:///{tmp_path}/p.db", "evidence_dir": str(tmp_path / "e"),
                        "eventlog_path": str(tmp_path / "l.jsonl"), "artifacts_dir": str(tmp_path / "a")})
    return Context.from_settings(s)


def _walk(ctx, tmp_path):
    """P1 walks north on camera A from (0, 0) to (0, 4) over four seconds, then appears on B 30 s later."""
    m = CameraModel.from_krtd(_krtd(tmp_path))
    ts = [T0 + i * 0.25 for i in range(17)]
    feet = m.project(np.array([[0.0, i * 0.25, 0.0] for i in range(17)]))
    boxes = [[u - 20, v - 160, u + 20, v] for u, v in feet]
    ctx.store.put("identity", "P1", {"global_id": "P1"})
    for tid, cam, a, b, bx, tt in (("t1", "A", ts[0], ts[-1], boxes, ts), ("t2", "B", ts[-1] + 30, ts[-1] + 40, [[0, 0, 10, 10]], [ts[-1] + 30])):
        ctx.store.put("tracklet", tid, {"tracklet_id": tid, "camera_id": cam, "local_track_id": 1, "start_ts": a, "end_ts": b, "n_frames": 10,
                                        "global_id": "P1", "verdict": "known"}, camera_id=cam, ts=a, global_id="P1", status="known")
        ctx.store.put("track_boxes", tid, {"tracklet_id": tid, "camera_id": cam, "ts": tt, "boxes": bx}, camera_id=cam, ts=a)


def test_an_identity_path_has_ground_points_clips_and_moves(tmp_path):
    ctx = _ctx(tmp_path)
    _walk(ctx, tmp_path)
    p = identity_path(ctx, "P1")
    first, second = p["segments"]
    assert first["clip"] == "/api/clip?tracklet_id=t1" and second["ground_path"] is None
    north = [pt["north"] for pt in first["ground_path"]]
    assert len(north) == 5 and north == sorted(north) and north[0] == pytest.approx(0.25, abs=0.3) and north[-1] == pytest.approx(4.0, abs=0.01)
    assert all(abs(pt["east"]) < 0.01 and "lat" in pt for pt in first["ground_path"])
    assert p["moves"] == [{"from_camera": "A", "to_camera": "B", "left_ts": first["end_ts"], "arrived_ts": second["start_ts"], "transit_s": 30.0,
                           "from_tracklet": "t1", "to_tracklet": "t2"}]
    assert p["ground_segments"] == 1 and "1 of 2" in p["ground_note"]


def test_the_api_serves_paths_and_cameras(tmp_path):
    ctx = _ctx(tmp_path)
    _walk(ctx, tmp_path)
    client = TestClient(create_app(ctx, start_live=False))
    body = client.get("/api/identities/P1/path").json()
    assert [s["camera_id"] for s in body["segments"]] == ["A", "B"] and body["source"]
    assert client.get("/api/identities/P1/path", params={"ts_from": T0 + 20}).json()["segments"][0]["camera_id"] == "B"
    assert client.get("/api/identities/P404/path").status_code == 404
    cams = client.get("/api/spatial/cameras").json()
    assert cams["without_model"] == ["B"] and cams["cameras"][0]["camera_id"] == "A"
    assert cams["cameras"][0]["height_m"] == pytest.approx(6.0) and cams["cameras"][0]["bearing_deg"] == pytest.approx(0.0, abs=0.1)
    # A site without a buildings file answers 404 rather than an empty model.
    assert client.get("/api/spatial/mesh").status_code == 404
    glb = tmp_path / "site.glb"
    glb.write_bytes(b"glTF-test")
    ctx.settings.spatial.site_mesh = str(glb)
    r = client.get("/api/spatial/mesh")
    assert r.status_code == 200 and r.content == b"glTF-test" and r.headers["content-type"] == "model/gltf-binary"


def test_the_site_a_models_put_the_ground_in_front_of_each_camera():
    site = SpatialSite.from_settings(load_settings("configs/sites/meva_a.yaml"))
    assert sorted(site.models) == ["G339", "G340", "G341", "G424", "G505", "G506"]
    for cam, m in site.models.items():
        w, h = 2 * m.K[0, 2], 2 * m.K[1, 2]
        px = np.array([[w / 2, h * 0.95], [w * 0.2, h * 0.9], [w * 0.8, h * 0.9]])
        g = m.ground_points(px)
        assert not np.isnan(g).any(), cam
        assert np.all(np.hypot(*(g - m.centre[:2]).T) < 80), cam
        assert np.abs(m.project(np.hstack([g, np.zeros((3, 1))])) - px).max() < 1.0, cam


def test_a_track_walked_by_a_gps_logger_is_matched_and_the_shifted_clock_is_not(tmp_path):
    import gzip
    import json as _json
    from datetime import timezone

    from parallax.spatial.evaluate import evaluate, load_gps, match_path
    from parallax.spatial.ground import latlon_from_enu

    ctx = _ctx(tmp_path)
    _walk(ctx, tmp_path)
    lat0, lon0 = 39.04977294, -85.52924953
    # The logger walks the same line at the same wall time: 0 to 4 m north over four seconds, then on
    # north at the same pace, with a point every second, recorded in UTC. Platform timestamps are true
    # Unix times, so the UTC reading of the same instant needs no shift.
    rows = []
    for k in range(-20, 40):
        lat, lon = latlon_from_enu(0.0, k * 1.0, lat0, lon0)
        utc = datetime.fromtimestamp(T0 + k, timezone.utc)
        rows.append({"logger": "G1", "utc": utc.strftime("%Y-%m-%dT%H:%M:%SZ"), "lat": lat, "lon": lon})
    gz = tmp_path / "gps.jsonl.gz"
    with gzip.open(gz, "wt", encoding="utf-8") as f:
        f.write("\n".join(_json.dumps(r) for r in rows))
    ctx.settings.spatial.truth_gps = str(gz)
    gps = load_gps(str(gz), lat0, lon0)
    assert gps["G1"][0][20] == pytest.approx(T0)
    path = identity_path(ctx, "P1")["segments"][0]["ground_path"]
    m = match_path(path, gps, 0.0, 3.0)
    assert m["logger"] == "G1" and m["median_m"] < 0.6
    assert match_path(path, gps, 300.0, 3.0) is None
    res = evaluate(ctx, match_radius_m=3.0, min_points=3)
    pe = res["path_error"]
    assert pe["matched"] == 1 and pe["control_matched"] == 0 and pe["error_m"]["median"] < 0.6
    assert res["transition_error"] is None and "one day" in res["transition_error_note"]


def test_a_rotated_model_frame_is_turned_into_true_east_and_north(tmp_path):
    ctx = _ctx(tmp_path)
    _walk(ctx, tmp_path)
    plain = identity_path(ctx, "P1")["segments"][0]["ground_path"][-1]
    ctx.settings.spatial.frame_rotation_deg = 180.0
    from parallax.spatial import trajectory

    trajectory._site.cache_clear()
    turned = identity_path(ctx, "P1")["segments"][0]["ground_path"][-1]
    assert turned["north"] == pytest.approx(-plain["north"], abs=0.01) and turned["east"] == pytest.approx(-plain["east"], abs=0.01)


def test_report_tables_show_the_shifted_clock_control_and_skip_unmeasured_parts():
    from parallax.spatial.evaluate import report_tables

    stats = {"n": 3, "median": 5.0, "p90": 8.0, "mean": 5.5}
    result = {
        "path_error": {"match_radius_m": 10.0, "control_shift_s": 300.0, "control_matched": 2,
                       "error_m": stats, "error_m_by_camera": {"G2": stats, "G1": stats}},
        "transition_error": {"by_pair": []},
    }
    tables = report_tables(result)
    assert len(tables) == 1
    rows = tables[0]["rows"]
    assert [r[0] for r in rows[:2]] == ["G1", "G2"]
    assert rows[-1][0].startswith("control") and rows[-1][1] == 2
    assert all(len(r) == len(tables[0]["columns"]) for r in rows)
    assert report_tables({"path_error": None, "transition_error": None}) == []
