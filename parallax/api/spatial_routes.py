"""Trajectory and site geometry endpoints (Phase A P3).

``GET /api/identities/{global_id}/path`` returns one identity's path over time across cameras: each
sighting with its clip and, on a modelled camera, its ground path, and the moves between cameras.
``GET /api/spatial/cameras`` says where each modelled camera stands and which way it looks.
``GET /api/spatial/layout`` is the site as the 3D view draws it: cameras in metres and, on a site with
a floor plan, its floors, walls, rooms and labels.
``GET /api/spatial/mesh`` is the site's buildings as a GLB, where the site has one.
"""

from __future__ import annotations

from typing import Any, Optional

from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse

from parallax.core.context import Context
from parallax.spatial.ground import CameraModelError
from parallax.spatial.layout import LayoutError, mesh_path, site_layout
from parallax.spatial.trajectory import SpatialSite, identity_path


def spatial_router(ctx: Context) -> APIRouter:
    r = APIRouter(tags=["spatial"])

    def site() -> SpatialSite:
        try:
            return SpatialSite.from_settings(ctx.settings)
        except (OSError, CameraModelError) as e:
            raise HTTPException(409, f"a camera model of this site could not be read: {e}") from e

    @r.get("/api/identities/{global_id}/path")
    def path(global_id: str, ts_from: Optional[float] = None, ts_to: Optional[float] = None) -> dict[str, Any]:
        if not ctx.store.get("identity", global_id):
            raise HTTPException(404, "unknown identity")
        if ts_from is not None and ts_to is not None and ts_to < ts_from:
            raise HTTPException(400, "ts_to is before ts_from")
        site()
        return identity_path(ctx, global_id, ts_from, ts_to)

    @r.get("/api/spatial/cameras")
    def cameras() -> dict[str, Any]:
        s = site()
        configured = sorted({c.camera_id for c in ctx.settings.cameras})
        return {"site_id": ctx.settings.site, "cameras": s.camera_summary(), "without_model": [c for c in configured if c not in s.models],
                "origin": {"lat": s.cfg.origin_lat, "lon": s.cfg.origin_lon} if s.has_origin else None, "ground_z_m": s.cfg.ground_z_m}

    @r.get("/api/spatial/layout")
    def layout() -> dict[str, Any]:
        try:
            return site_layout(ctx.settings)
        except (OSError, CameraModelError, LayoutError) as e:
            raise HTTPException(409, f"the layout of this site could not be read: {e}") from e

    @r.get("/api/spatial/mesh")
    def mesh() -> FileResponse:
        p = mesh_path(ctx.settings)
        if p is None:
            raise HTTPException(404, "this site has no buildings file")
        return FileResponse(p, media_type="model/gltf-binary", headers={"Cache-Control": "private, max-age=86400"})

    return r
