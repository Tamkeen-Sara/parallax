"""Analytics endpoints (Phase A P2).

``GET /api/analytics`` lists the analytics of the site, the public set and the campus set, with
what produces each one and what ground truth it is checked against. ``GET /api/analytics/{name}``
computes one over a time range (``ts_from`` and ``ts_to`` in site seconds; both empty means
everything the site has stored), for one camera, or for the classes of one section or room for the
class based campus analytics. Every response repeats its source and its ground truth.
"""

from __future__ import annotations

from typing import Any, Optional

from fastapi import APIRouter, HTTPException

from parallax.analytics import campus, public
from parallax.core.context import Context
from parallax.core.timetable import TimetableError


def analytics_router(ctx: Context) -> APIRouter:
    r = APIRouter(tags=["analytics"])

    @r.get("/api/analytics")
    def catalogue() -> dict[str, Any]:
        # The campus range covers tracklets and the campus record kinds, so a site of classes only has a range too.
        lo, hi = campus.data_range(ctx)
        has_timetable = ctx.settings.timetable.configured
        items = [{"name": k, "set": "public", **v, "ground_truth": public.ground_truth(ctx, k)} for k, v in public.CATALOGUE.items()]
        items += [{"name": k, "set": "campus", "needs_timetable": k in campus.CLASS_BASED, **v}
                  for k, v in campus.CATALOGUE.items() if k not in public.CATALOGUE]
        return {"site_id": ctx.settings.site, "data_from": lo, "data_to": hi, "has_truth": bool(ctx.settings.analytics.truth_dir),
                "has_timetable": has_timetable, "synthetic": ctx.settings.analytics.synthetic, "analytics": items}

    @r.get("/api/analytics/class")
    def class_detail(room: str, start: float) -> dict[str, Any]:
        """One class in detail: who was in the room, when, doing what, and a suggestion for the register."""
        try:
            d = campus.class_detail(ctx, room, start)
        except (TimetableError, OSError) as e:
            raise HTTPException(409, f"the site timetable could not be read: {e}") from e
        if not d["found"]:
            raise HTTPException(404, d["note"])
        return {"site_id": ctx.settings.site, **d}

    @r.get("/api/analytics/{name}")
    def analytic(name: str, ts_from: Optional[float] = None, ts_to: Optional[float] = None, camera_id: Optional[str] = None,
                 bin_s: Optional[float] = None, section: Optional[str] = None, room: Optional[str] = None) -> dict[str, Any]:
        if name not in public.CATALOGUE and name not in campus.CATALOGUE:
            raise HTTPException(404, f"unknown analytic; one of {', '.join([*public.CATALOGUE, *campus.CATALOGUE])}")
        if ts_from is not None and ts_to is not None and ts_to < ts_from:
            raise HTTPException(400, "ts_to is before ts_from")
        if bin_s is not None and not 10 <= bin_s <= 86_400:
            raise HTTPException(400, "bin_s is between 10 seconds and one day")
        if name in public.CATALOGUE:
            opts = {"bin_s": bin_s} if name == "occupancy" else {}
            return public.compute(ctx, name, ts_from, ts_to, camera_id, **opts)
        if ts_from is None and ts_to is None:
            ts_from, ts_to = campus.data_range(ctx)
        if ts_from is None or ts_to is None:
            return {"analytic": name, "set": "campus", "site_id": ctx.settings.site, "rows": [],
                    "rows_note": "This site has stored nothing yet, so there is no range to compute over", **campus.CATALOGUE[name]}
        try:
            return campus.compute(ctx, name, ts_from, ts_to, camera_id=camera_id, section=section, room=room, bin_s=bin_s)
        except (TimetableError, OSError) as e:
            raise HTTPException(409, f"the site timetable could not be read: {e}") from e

    return r
