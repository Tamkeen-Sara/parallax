"""Camera models and the ground plane (Phase A P3).

A KRTD camera model maps a point of the site to a pixel: ``x = K (R X + T)``, with lens distortion
``D`` in the OpenCV convention. The MEVA models share one east, north, up frame in metres. Going
the other way, a person's foot point (the bottom centre of the box) is undistorted, turned into a
ray from the camera centre, and intersected with the ground plane ``z = ground_z``. That gives where
the person stood, in metres, which is what makes paths comparable across cameras and with GPS.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import cv2
import numpy as np


class CameraModelError(ValueError):
    pass


@dataclass
class CameraModel:
    K: np.ndarray
    R: np.ndarray
    T: np.ndarray
    D: np.ndarray
    source: str = ""

    @classmethod
    def from_krtd(cls, path: str | Path) -> "CameraModel":
        """Read a KRTD file: three rows of K, three of R, one of T and one of D."""
        rows = [line.split() for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]
        if len(rows) < 7:
            raise CameraModelError(f"{path} has {len(rows)} rows; a KRTD file has at least seven (K, R, T)")
        try:
            K = np.array(rows[0:3], float)
            R = np.array(rows[3:6], float)
            T = np.array(rows[6], float)
            D = np.array(rows[7], float) if len(rows) > 7 else np.zeros(0)
        except ValueError as e:
            raise CameraModelError(f"{path} is not a KRTD file: {e}") from e
        if K.shape != (3, 3) or R.shape != (3, 3) or T.shape != (3,):
            raise CameraModelError(f"{path}: K and R must be 3 by 3 and T three values")
        if not np.allclose(R @ R.T, np.eye(3), atol=1e-3):
            raise CameraModelError(f"{path}: R is not a rotation")
        return cls(K, R, T, D, str(path))

    @property
    def centre(self) -> np.ndarray:
        """The camera centre in the site frame."""
        return -self.R.T @ self.T

    def project(self, X: np.ndarray) -> np.ndarray:
        """Pixels of site points ``X`` (N by 3), with distortion; used to check the inverse."""
        rvec, _ = cv2.Rodrigues(self.R)
        px, _ = cv2.projectPoints(np.asarray(X, float).reshape(-1, 1, 3), rvec, self.T, self.K, self._dist())
        return px.reshape(-1, 2)

    def _dist(self) -> np.ndarray:
        return self.D if self.D.size else np.zeros(4)

    def ground_points(self, pixels: np.ndarray, ground_z: float = 0.0, max_range_m: float = 250.0) -> np.ndarray:
        """East and north of the ground point under each pixel (N by 2), NaN where the ray misses
        the ground in front of the camera or lands beyond ``max_range_m``."""
        px = np.asarray(pixels, float).reshape(-1, 1, 2)
        norm = cv2.undistortPoints(px, self.K, self._dist()).reshape(-1, 2)
        rays_cam = np.hstack([norm, np.ones((len(norm), 1))])
        rays = rays_cam @ self.R  # each row is R.T @ ray
        c = self.centre
        out = np.full((len(rays), 2), np.nan)
        dz = rays[:, 2]
        ok = np.abs(dz) > 1e-9
        s = np.where(ok, (ground_z - c[2]) / np.where(ok, dz, 1.0), -1.0)
        hit = c[None, :] + s[:, None] * rays
        good = ok & (s > 0) & (np.hypot(hit[:, 0] - c[0], hit[:, 1] - c[1]) <= max_range_m)
        out[good] = hit[good, :2]
        return out


# A local east, north frame around the origin. Over a site a few hundred metres across the flat
# approximation is off by well under a centimetre, far below GPS and projection error.
def _metres_per_degree(lat0: float) -> tuple[float, float]:
    phi = math.radians(lat0)
    m_lat = 111132.954 - 559.822 * math.cos(2 * phi) + 1.175 * math.cos(4 * phi)
    m_lon = 111412.84 * math.cos(phi) - 93.5 * math.cos(3 * phi)
    return m_lat, m_lon


def enu_from_latlon(lat: float, lon: float, lat0: float, lon0: float) -> tuple[float, float]:
    m_lat, m_lon = _metres_per_degree(lat0)
    return (lon - lon0) * m_lon, (lat - lat0) * m_lat


def latlon_from_enu(east: float, north: float, lat0: float, lon0: float) -> tuple[float, float]:
    m_lat, m_lon = _metres_per_degree(lat0)
    return lat0 + north / m_lat, lon0 + east / m_lon


def foot_points(boxes: list[list[float]]) -> np.ndarray:
    """Bottom centre of each ``[x1, y1, x2, y2]`` box: where the person touches the ground."""
    b = np.asarray(boxes, float).reshape(-1, 4)
    return np.stack([(b[:, 0] + b[:, 2]) / 2.0, b[:, 3]], axis=1)


def resample(ts: list[float], values: np.ndarray, step_s: float) -> tuple[list[float], np.ndarray]:
    """Keep the median value of each ``step_s`` window, so a path has an even, light density and a
    single bad box does not bend it."""
    if not len(ts):
        return [], np.zeros((0, values.shape[1] if values.ndim == 2 else 0))
    t = np.asarray(ts, float)
    bins = np.floor((t - t[0]) / max(step_s, 1e-6)).astype(int)
    out_t, out_v = [], []
    for b in np.unique(bins):
        m = bins == b
        v = values[m]
        v = v[~np.isnan(v).any(axis=1)] if v.ndim == 2 else v
        if len(v):
            out_t.append(float(np.median(t[m])))
            out_v.append(np.median(v, axis=0))
    return out_t, (np.array(out_v) if out_v else np.zeros((0, values.shape[1])))


def camera_model(path: Optional[str]) -> Optional[CameraModel]:
    return CameraModel.from_krtd(path) if path else None
