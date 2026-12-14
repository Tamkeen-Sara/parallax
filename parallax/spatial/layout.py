"""The layout of a site for the 3D view (Phase A U2, P3).

A layout says where each camera stands and which way it looks, in metres, in the scene's frame: x to
the east, z to the south (the scene's ground is the x, z plane and its up axis is y), so a camera
looking along ``yaw_rad`` looks towards ``(-sin yaw, 0, -cos yaw)``. It comes from one of two places:

* KRTD camera models (``spatial.camera_models``, MEVA site A): positions and bearings are read from
  the models, after the site's frame rotation, so the 3D view and the ground paths agree.
* A floor plan file (``spatial.layout_file``, the campus until its scans arrive): floors, walls with
  door gaps, rooms, labels and the cameras, drawn from the site survey.

Cameras of the site with no position in either are listed in ``without_position`` instead of being
placed anywhere. A plan may place cameras the site does not stream (the plan covers the whole floor, a
site may hold one camera of it); those carry ``on_site: false`` and have no feed. Where the site's ids
differ from the plan's, ``spatial.layout_ids`` maps one onto the other.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

from parallax.core.config import Settings
from parallax.spatial.trajectory import SpatialSite


class LayoutError(ValueError):
    """A floor plan file that cannot be used."""


PLAN_KEYS = ("floors", "walls", "rooms", "labels")


def _plan(path: Path) -> dict[str, Any]:
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as e:
        raise LayoutError(f"floor plan {path.name} could not be read: {e}") from e
    cams = doc.get("cameras")
    if not isinstance(cams, list) or not cams:
        raise LayoutError(f"floor plan {path.name} places no cameras")
    for c in cams:
        missing = [k for k in ("camera_id", "x", "z", "yaw_rad") if k not in c]
        if missing:
            raise LayoutError(f"floor plan {path.name}: camera {c.get('camera_id', '?')} lacks {', '.join(missing)}")
    return doc


def site_layout(settings: Settings, base: Path = Path(".")) -> dict[str, Any]:
    """The layout of the configured site, for ``GET /api/spatial/layout``."""
    names = {c.camera_id: c.name for c in settings.cameras}
    cfg = settings.spatial
    cameras: list[dict[str, Any]] = []
    plan = None
    if cfg.layout_file:
        p = Path(cfg.layout_file)
        doc = _plan(p if p.is_absolute() else base / p)
        plan = {k: doc.get(k, []) for k in PLAN_KEYS}
        plan_ids = {str(c["camera_id"]) for c in doc["cameras"]}
        unknown = sorted(pid for pid in cfg.layout_ids.values() if pid not in plan_ids)
        if unknown:
            raise LayoutError(f"spatial.layout_ids names cameras the floor plan does not place: {', '.join(unknown)}")
        # A plan camera takes the site's id where the site maps one onto it, so the scene, the live tracks
        # and the stream all speak of the same camera.
        site_id = {pid: cid for cid, pid in cfg.layout_ids.items()}
        for c in doc["cameras"]:
            cid = site_id.get(str(c["camera_id"]), str(c["camera_id"]))
            cameras.append({
                "camera_id": cid, "name": names.get(cid) or c.get("name") or cid,
                "x": float(c["x"]), "z": float(c["z"]), "height_m": float(c.get("height_m", 2.9)), "yaw_rad": float(c["yaw_rad"]),
                "on_site": cid in names,
            })
        kind, source = "plan", f"floor plan {Path(cfg.layout_file).name}"
    else:
        kind, source = "krtd", "KRTD camera models of the site"
    if cfg.camera_models:
        placed = {c["camera_id"] for c in cameras}
        for row in SpatialSite.from_settings(settings).camera_summary():
            if row["camera_id"] in placed:
                continue
            # Scene x is east and scene z is south; a compass bearing b looks along (sin b, -cos b).
            cameras.append({
                "camera_id": row["camera_id"], "name": names.get(row["camera_id"]) or row["camera_id"],
                "x": row["east"], "z": -row["north"], "height_m": row["height_m"], "yaw_rad": round(-math.radians(row["bearing_deg"]), 4),
                "on_site": row["camera_id"] in names,
            })
        if kind == "plan":
            source += " and KRTD camera models"
    placed = {c["camera_id"] for c in cameras}
    mesh, mesh_note = None, None
    if cfg.site_mesh:
        if mesh_path(settings, base) is not None:
            # The mesh keeps the models' heights, so it is lowered by the ground height the cameras use.
            mesh = {"url": "/api/spatial/mesh", "y_offset_m": 0.0 - cfg.ground_z_m, "credit": _mesh_credit(mesh_path(settings, base))}
        else:
            mesh_note = f"the buildings file {Path(cfg.site_mesh).name} is configured but not in the data folder yet"
    return {
        "site_id": settings.site,
        "kind": kind,
        "units": "m",
        "cameras": cameras,
        "plan": plan,
        "without_position": sorted(cid for cid in names if cid not in placed),
        "source": source,
        "mesh": mesh,
        "mesh_note": mesh_note,
    }


def mesh_path(settings: Settings, base: Path = Path(".")) -> Path | None:
    """The site's buildings file, or None when none is configured or it is not on disk."""
    name = settings.spatial.site_mesh
    if not name:
        return None
    p = Path(name) if Path(name).is_absolute() else base / name
    return p if p.is_file() else None



def _mesh_credit(glb: Path | None) -> str | None:
    """The licence line of the buildings file, from the report that scripts/meva/site_mesh.py writes beside it."""
    if glb is None:
        return None
    try:
        return json.loads(glb.with_suffix(".json").read_text(encoding="utf-8")).get("licence")
    except (OSError, json.JSONDecodeError):
        return None
