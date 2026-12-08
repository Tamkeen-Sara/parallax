"""One identity's path over time across cameras (Phase A P3).

Each sighting is a segment: the camera, its time range, a clip of the footage, and, when the camera
has a model, the ground path in metres (east, north) and in latitude and longitude. Between two
segments the path records the move: from which camera to which, and how long it took. The ground
path is computed from the boxes Module 2 stores for every tracklet, so it needs no change to the
live pipeline and works on any replayed store.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any, Optional

import numpy as np

from parallax.core.config import Settings, SpatialConfig
from parallax.core.context import Context
from parallax.spatial.ground import CameraModel, foot_points, latlon_from_enu, resample


class SpatialSite:
    """The camera models of one site and the ground plane they share."""

    def __init__(self, cfg: SpatialConfig, base: Path = Path(".")):
        self.cfg = cfg
        self.models: dict[str, CameraModel] = {}
        for cam, path in cfg.camera_models.items():
            p = Path(path)
            self.models[cam] = CameraModel.from_krtd(p if p.is_absolute() else base / p)

    @classmethod
    def from_settings(cls, settings: Settings) -> "SpatialSite":
        return _site(settings.spatial.model_dump_json())

    def to_enu(self, en: np.ndarray) -> np.ndarray:
        """Turn points of the models' frame (N by 2) into true east and north."""
        th = np.radians(self.cfg.frame_rotation_deg)
        if th == 0.0:
            return en
        rot = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
        return en @ rot.T

    @property
    def has_origin(self) -> bool:
        return self.cfg.origin_lat is not None and self.cfg.origin_lon is not None

    def ground_path(self, camera_id: str, ts: list[float], boxes: list[list[float]]) -> Optional[list[dict[str, float]]]:
        """Points of ``ts`` and ``east``, ``north`` (and ``lat``, ``lon`` with an origin) every
        ``path_step_s``; ``None`` when the camera has no model."""
        model = self.models.get(camera_id)
        if model is None or not boxes:
            return None
        ground = model.ground_points(foot_points(boxes), self.cfg.ground_z_m, self.cfg.max_range_m)
        t, en = resample(ts, ground, self.cfg.path_step_s)
        en = self.to_enu(en) if len(en) else en
        out = []
        for ti, (e, n) in zip(t, en):
            pt = {"ts": round(ti, 3), "east": round(float(e), 2), "north": round(float(n), 2)}
            if self.has_origin:
                lat, lon = latlon_from_enu(float(e), float(n), self.cfg.origin_lat, self.cfg.origin_lon)  # type: ignore[arg-type]
                pt.update(lat=round(lat, 7), lon=round(lon, 7))
            out.append(pt)
        return out

    def camera_summary(self) -> list[dict[str, Any]]:
        """Where each modelled camera stands, for drawing the site."""
        rows = []
        for cam, m in sorted(self.models.items()):
            c = m.centre
            ce, cn = self.to_enu(c[None, :2])[0]
            row = {"camera_id": cam, "east": round(float(ce), 2), "north": round(float(cn), 2), "height_m": round(float(c[2] - self.cfg.ground_z_m), 2)}
            # The direction the camera looks, flattened onto the ground, as a compass bearing.
            look = self.to_enu((m.R.T @ np.array([0.0, 0.0, 1.0]))[None, :2])[0]
            row["bearing_deg"] = round(float(np.degrees(np.arctan2(look[0], look[1])) % 360), 1)
            c = np.array([ce, cn])
            if self.has_origin:
                lat, lon = latlon_from_enu(float(c[0]), float(c[1]), self.cfg.origin_lat, self.cfg.origin_lon)  # type: ignore[arg-type]
                row.update(lat=round(lat, 7), lon=round(lon, 7))
            rows.append(row)
        return rows


@lru_cache(maxsize=8)
def _site(cfg_json: str) -> SpatialSite:
    return SpatialSite(SpatialConfig.model_validate_json(cfg_json))


def segment_path(ctx: Context, tracklet: dict[str, Any], site: Optional[SpatialSite] = None) -> Optional[list[dict[str, float]]]:
    """The ground path of one stored tracklet, from its stored boxes."""
    site = site or SpatialSite.from_settings(ctx.settings)
    if tracklet["camera_id"] not in site.models:
        return None
    tb = ctx.store.get("track_boxes", tracklet["tracklet_id"])
    if not tb:
        return None
    return site.ground_path(tracklet["camera_id"], tb.get("ts", []), tb.get("boxes", []))


def identity_path(ctx: Context, global_id: str, ts_from: Optional[float] = None, ts_to: Optional[float] = None) -> dict[str, Any]:
    """Every sighting of ``global_id`` in time order, with its clip and ground path, and the moves
    between cameras."""
    site = SpatialSite.from_settings(ctx.settings)
    docs = ctx.store.query("tracklet", global_id=global_id, limit=100_000, newest_first=False)
    docs = [d for d in docs if (ts_from is None or d["end_ts"] >= ts_from) and (ts_to is None or d["start_ts"] <= ts_to)]
    docs.sort(key=lambda d: (d["start_ts"], d["tracklet_id"]))
    segments, moves = [], []
    for d in docs:
        path = segment_path(ctx, d, site)
        segments.append({
            "tracklet_id": d["tracklet_id"], "camera_id": d["camera_id"], "start_ts": d["start_ts"], "end_ts": d["end_ts"],
            "verdict": d.get("verdict"), "thumb_ref": d.get("thumb_ref"),
            "clip": f"/api/clip?tracklet_id={d['tracklet_id']}", "ground_path": path,
        })
    for a, b in zip(segments, segments[1:]):
        if a["camera_id"] != b["camera_id"]:
            moves.append({"from_camera": a["camera_id"], "to_camera": b["camera_id"], "left_ts": a["end_ts"], "arrived_ts": b["start_ts"],
                          "transit_s": round(b["start_ts"] - a["end_ts"], 2), "from_tracklet": a["tracklet_id"], "to_tracklet": b["tracklet_id"]})
    with_ground = sum(1 for s in segments if s["ground_path"])
    return {
        "global_id": global_id, "site_id": ctx.settings.site, "segments": segments, "moves": moves,
        "cameras": sorted({s["camera_id"] for s in segments}),
        "ground_segments": with_ground,
        "ground_note": None if with_ground == len(segments) else (
            f"{len(segments) - with_ground} of {len(segments)} sightings are on cameras without a camera model, so they have no ground path"),
        "source": "Module 2 tracklets and their stored boxes, projected through the site's KRTD camera models onto the ground plane",
    }
