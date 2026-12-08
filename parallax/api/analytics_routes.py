"""Analytics endpoints (Phase A P2).

``GET /api/analytics`` lists the analytics of the site with what produces each one and what ground
truth it is checked against. ``GET /api/analytics/{name}`` computes one over a time range
(``ts_from`` and ``ts_to`` in site seconds; both empty means everything the site has stored),
optionally for one camera. Every response repeats its source and its ground truth.
"""

from __future__ import annotations

from typing import Any, Optional

from fastapi import APIRouter, HTTPException

from parallax.analytics.public import CATALOGUE, compute, data_range
from parallax.core.context import Context


def analytics_router(ctx: Context) -> APIRouter:
    r = APIRouter(tags=["analytics"])

    @r.get("/api/analytics")
    def catalogue() -> dict[str, Any]:
        lo, hi = data_range(ctx)
        return {"site_id": ctx.settings.site, "data_from": lo, "data_to": hi,
                "has_truth": bool(ctx.settings.analytics.truth_dir),
                "analytics": [{"name": k, **v} for k, v in CATALOGUE.items()]}

    @r.get("/api/analytics/{name}")
    def analytic(name: str, ts_from: Optional[float] = None, ts_to: Optional[float] = None, camera_id: Optional[str] = None,
                 bin_s: Optional[float] = None) -> dict[str, Any]:
        if name not in CATALOGUE:
            raise HTTPException(404, f"unknown analytic; one of {', '.join(CATALOGUE)}")
        if ts_from is not None and ts_to is not None and ts_to < ts_from:
            raise HTTPException(400, "ts_to is before ts_from")
        if bin_s is not None and not 10 <= bin_s <= 86_400:
            raise HTTPException(400, "bin_s is between 10 seconds and one day")
        opts = {"bin_s": bin_s} if name == "occupancy" else {}
        return compute(ctx, name, ts_from, ts_to, camera_id, **opts)

    return r
