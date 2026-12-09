"""U2 step 4: the site layout for the 3D view, and live tracks placed on the ground."""

from __future__ import annotations

import math
from pathlib import Path
from types import SimpleNamespace

import pytest

from parallax.core.config import Settings
from parallax.core.schemas import BBox
from parallax.live.runtime import Runtime
from parallax.spatial import trajectory
from parallax.spatial.layout import LayoutError, site_layout
from tests.test_spatial import _krtd

ROOT = Path(__file__).resolve().parents[1]


def _cams(*ids):
    return [{"camera_id": c, "name": f"Camera {c}", "site": "s", "source": f"{c}.mp4", "start_time": "2018-03-07T11:05:00"} for c in ids]


def test_a_krtd_site_places_its_modelled_cameras_and_lists_the_rest(tmp_path):
    trajectory._site.cache_clear()
    s = Settings(site="s", cameras=_cams("A", "B"), spatial={"camera_models": {"A": _krtd(tmp_path)}})
    out = site_layout(s)
    assert out["kind"] == "krtd" and out["plan"] is None and out["without_position"] == ["B"]
    (a,) = out["cameras"]
    # The test camera stands at east 0, north -20, 6 m up, and looks north: scene z is south, and
    # looking north is looking along -z, which is yaw 0.
    assert a["x"] == pytest.approx(0.0, abs=0.01) and a["z"] == pytest.approx(20.0, abs=0.01) and a["height_m"] == pytest.approx(6.0, abs=0.01)
    assert math.cos(a["yaw_rad"]) == pytest.approx(1.0, abs=1e-3)
    assert a["name"] == "Camera A"


def test_the_seecs_plan_places_its_cameras_and_draws_its_rooms():
    plan = ROOT / "configs" / "sites" / "layouts" / "seecs_plan.json"
    s = Settings(site="seecs", data_class="campus", cameras=_cams("F08", "F99"), spatial={"layout_file": str(plan)})
    out = site_layout(s)
    assert out["kind"] == "plan" and out["without_position"] == ["F99"]
    assert {c["camera_id"] for c in out["cameras"]} >= {"F08", "F10", "F09"}
    assert len(out["plan"]["rooms"]) == 6 and out["plan"]["walls"]
    f08 = next(c for c in out["cameras"] if c["camera_id"] == "F08")
    assert f08["name"] == "Camera F08" and f08["on_site"] is True
    assert next(c for c in out["cameras"] if c["camera_id"] == "F10")["on_site"] is False


def test_a_site_whose_ids_differ_from_the_plan_maps_them_with_layout_ids():
    plan = ROOT / "configs" / "sites" / "layouts" / "seecs_plan.json"
    s = Settings(site="campus_real", data_class="campus", cameras=_cams("cr01"),
                 spatial={"layout_file": str(plan), "layout_ids": {"cr01": "F01"}})
    out = site_layout(s)
    ids = {c["camera_id"] for c in out["cameras"]}
    assert "cr01" in ids and "F01" not in ids and out["without_position"] == []
    assert next(c for c in out["cameras"] if c["camera_id"] == "cr01")["on_site"] is True
    bad = Settings(site="s", cameras=_cams("cr01"), spatial={"layout_file": str(plan), "layout_ids": {"cr01": "F77"}})
    with pytest.raises(LayoutError, match="F77"):
        site_layout(bad)


def test_a_plan_without_cameras_is_refused(tmp_path):
    bad = tmp_path / "plan.json"
    bad.write_text('{"floors": []}')
    with pytest.raises(LayoutError, match="places no cameras"):
        site_layout(Settings(site="s", cameras=_cams("A"), spatial={"layout_file": str(bad)}))


def test_live_tracks_on_a_modelled_camera_carry_their_ground_position(tmp_path):
    trajectory._site.cache_clear()
    s = Settings(site="s", cameras=_cams("A", "B"), spatial={"camera_models": {"A": _krtd(tmp_path)}})
    site = trajectory.SpatialSite.from_settings(s)
    fake = SimpleNamespace(spatial=site)
    # A person whose feet are on the image centre line, low in the frame, stands north of the camera.
    persons = [SimpleNamespace(bbox=BBox(x1=940, y1=700, x2=980, y2=900)), SimpleNamespace(bbox=BBox(x1=940, y1=-400, x2=980, y2=-300))]
    out = Runtime._ground(fake, "A", persons)
    assert "ground" in out[0] and out[0]["ground"][1] > -20 and abs(out[0]["ground"][0]) < 1.0
    # Feet above the horizon land nowhere, so that track has no ground position.
    assert out[1] == {}
    assert Runtime._ground(fake, "B", persons) == [{}, {}]


def test_a_configured_buildings_file_is_offered_only_once_it_is_on_disk(tmp_path):
    trajectory._site.cache_clear()
    glb = tmp_path / "site.glb"
    s = Settings(site="s", cameras=_cams("A"), spatial={"camera_models": {"A": _krtd(tmp_path)}, "site_mesh": str(glb), "ground_z_m": 1.5})
    out = site_layout(s)
    assert out["mesh"] is None and "not in the data folder" in out["mesh_note"]
    glb.write_bytes(b"glTF")
    out = site_layout(s)
    assert out["mesh"] == {"url": "/api/spatial/mesh", "y_offset_m": -1.5, "credit": None} and out["mesh_note"] is None
    (tmp_path / "site.json").write_text('{"licence": "MEVA, CC BY 4.0"}')
    assert site_layout(s)["mesh"]["credit"] == "MEVA, CC BY 4.0"
    assert site_layout(Settings(site="s", cameras=_cams("A"), spatial={"camera_models": {"A": _krtd(tmp_path)}}))["mesh"] is None
