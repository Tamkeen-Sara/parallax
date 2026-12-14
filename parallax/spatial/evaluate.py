"""Trajectory evaluation against public truth (Phase A P3).

Path error. MEVA's actors carried GPS loggers, but no label says which logger belongs to which
track, so each ground path is matched to the logger that stayed nearest to it over the path, and the
error is the median distance to that logger. Picking the nearest logger flatters the error, so the
same matching is also run with the GPS clock shifted by ``control_shift_s``: a path then lies near a
logger only by chance. The share of paths matched with the true clock, against the share matched
with the shifted clock, says whether the matches mean anything. GPS heights are too noisy to use,
so the error is in the ground plane only.

Transition time error. Transit times are learned from the tracks before ``split_ts`` and used to
predict the moves after it: the error of a move is its transit time less the learned median of its
camera pair. Moves whose two ends matched the same GPS logger are counted as confirmed by GPS.
"""

from __future__ import annotations

import gzip
import json
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import numpy as np

from parallax.core.context import Context
from parallax.core.sitetime import local, to_ts
from parallax.spatial import transitions as tr
from parallax.spatial.ground import enu_from_latlon
from parallax.spatial.trajectory import SpatialSite, segment_path


def load_gps(path: str | Path, lat0: float, lon0: float) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Each logger's points as Unix times and east, north metres. GPS times are UTC and platform
    timestamps are true Unix times on the site's clock, so no shift is needed."""
    p = Path(path)
    opener = gzip.open if p.suffix == ".gz" else open
    per: dict[str, list[tuple[float, float, float]]] = defaultdict(list)
    with opener(p, "rt", encoding="utf-8") as f:  # type: ignore[operator]
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            ts = datetime.strptime(r["utc"], "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc).timestamp()
            e, n = enu_from_latlon(float(r["lat"]), float(r["lon"]), lat0, lon0)
            per[str(r["logger"])].append((ts, e, n))
    out = {}
    for logger, pts in per.items():
        a = np.array(sorted(pts))
        out[logger] = (a[:, 0], a[:, 1:3])
    return out


def _at(track: tuple[np.ndarray, np.ndarray], ts: np.ndarray, max_gap_s: float) -> np.ndarray:
    """A logger's position at each time, linearly interpolated; NaN where its nearest point is more
    than ``max_gap_s`` away."""
    t, xy = track
    out = np.full((len(ts), 2), np.nan)
    if len(t) == 0:
        return out
    idx = np.clip(np.searchsorted(t, ts), 1, max(1, len(t) - 1))
    near = np.minimum(np.abs(t[np.clip(idx - 1, 0, len(t) - 1)] - ts), np.abs(t[np.clip(idx, 0, len(t) - 1)] - ts))
    ok = near <= max_gap_s
    if len(t) == 1:
        out[ok] = xy[0]
        return out
    for k in (0, 1):
        out[:, k] = np.interp(ts, t, xy[:, k])
    out[~ok] = np.nan
    return out


def match_path(path: list[dict[str, float]], gps: dict[str, tuple[np.ndarray, np.ndarray]], shift_s: float = 0.0,
               match_radius_m: float = 10.0, min_coverage: float = 0.5, max_gap_s: float = 12.0) -> Optional[dict[str, Any]]:
    """The logger nearest to a ground path, or None when none stays within ``match_radius_m``. The MEVA
    loggers record a point every 10 seconds, so a logger's position is interpolated across one such
    interval (``max_gap_s``) and no further."""
    ts = np.array([p["ts"] for p in path]) + shift_s
    xy = np.array([[p["east"], p["north"]] for p in path])
    best = None
    for logger, track in gps.items():
        if track[0][0] > ts[-1] + max_gap_s or track[0][-1] < ts[0] - max_gap_s:
            continue
        d = np.hypot(*(_at(track, ts, max_gap_s) - xy).T)
        cover = float(np.mean(~np.isnan(d)))
        if cover < min_coverage:
            continue
        med = float(np.nanmedian(d))
        if best is None or med < best["median_m"]:
            best = {"logger": logger, "median_m": med, "p90_m": float(np.nanpercentile(d, 90)), "coverage": cover}
    if best is None or best["median_m"] > match_radius_m:
        return None
    return best


def _summary(values: list[float]) -> dict[str, Any]:
    if not values:
        return {"n": 0, "median": None, "p90": None, "mean": None}
    a = np.array(values)
    return {"n": len(a), "median": round(float(np.median(a)), 2), "p90": round(float(np.percentile(a, 90)), 2), "mean": round(float(a.mean()), 2)}


def evaluate(ctx: Context, split_ts: Optional[float] = None, match_radius_m: float = 10.0, control_shift_s: float = 300.0,
             min_points: int = 3, key: str = "global_id") -> dict[str, Any]:
    """Path error against GPS and transition time error on held out moves."""
    sp = ctx.settings.spatial
    site = SpatialSite.from_settings(ctx.settings)
    docs = ctx.store.query("tracklet", limit=10_000_000, newest_first=False)
    paths: dict[str, list[dict[str, float]]] = {}
    for d in docs:
        if d["camera_id"] in site.models:
            p = segment_path(ctx, d, site)
            if p and len(p) >= min_points:
                paths[d["tracklet_id"]] = p
    result: dict[str, Any] = {
        "site_id": ctx.settings.site, "tracklets": len(docs), "on_modelled_cameras": sum(1 for d in docs if d["camera_id"] in site.models),
        "with_ground_path": len(paths), "modelled_cameras": sorted(site.models),
    }
    matched: dict[str, dict[str, Any]] = {}
    camera_of = {d["tracklet_id"]: d["camera_id"] for d in docs}
    if sp.truth_gps and site.has_origin:
        gps = load_gps(sp.truth_gps, sp.origin_lat, sp.origin_lon)  # type: ignore[arg-type]
        control = 0
        per_cam: dict[str, list[float]] = defaultdict(list)
        for tid, p in paths.items():
            m = match_path(p, gps, 0.0, match_radius_m)
            if m:
                matched[tid] = m
                per_cam[camera_of[tid]].append(m["median_m"])
            if match_path(p, gps, control_shift_s, match_radius_m):
                control += 1
        n = max(1, len(paths))
        result["path_error"] = {
            "method": "each ground path against the GPS logger nearest to it over the path; error in the ground plane",
            "match_radius_m": match_radius_m, "loggers": len(gps),
            "matched": len(matched), "matched_share": round(len(matched) / n, 4),
            "control_shift_s": control_shift_s, "control_matched": control, "control_matched_share": round(control / n, 4),
            "error_m": _summary([m["median_m"] for m in matched.values()]),
            "error_m_by_camera": {c: _summary(v) for c, v in sorted(per_cam.items())},
            "note": "matching to the nearest logger flatters the error; the control share shows how often a path lies near some logger by chance",
        }
    else:
        result["path_error"] = None
        result["path_error_note"] = "this site has no GPS truth or no model origin"
    if split_ts is None and docs:
        days = sorted({local(d["start_ts"]).date() for d in docs})
        split_ts = to_ts(datetime.combine(days[1], datetime.min.time())) if len(days) > 1 else None
    if split_ts is not None:
        learned = tr.learn([d for d in docs if d["start_ts"] < split_ts], key=key)
        medians = {(r["from_camera"], r["to_camera"]): r["median_s"] for r in learned["pairs"]}
        held = tr.moves([d for d in docs if d["start_ts"] >= split_ts], key=key)
        errs, confirmed, rows = [], 0, defaultdict(list)
        for mv in held:
            med = medians.get((mv["from_camera"], mv["to_camera"]))
            if med is not None:
                errs.append(abs(mv["transit_s"] - med))
                rows[(mv["from_camera"], mv["to_camera"])].append(mv["transit_s"] - med)
            a, b = matched.get(mv["from_tracklet"] or ""), matched.get(mv["to_tracklet"] or "")
            if a and b and a["logger"] == b["logger"]:
                confirmed += 1
        result["transition_error"] = {
            "split_ts": split_ts, "learned_moves": learned["moves"], "learned_pairs": len(learned["pairs"]),
            "held_out_moves": len(held), "predicted_moves": len(errs), "abs_error_s": _summary(errs),
            "by_pair": [{"from_camera": a, "to_camera": b, **_summary([abs(x) for x in v]), "bias_s": round(float(np.mean(v)), 2)}
                        for (a, b), v in sorted(rows.items())],
            "gps_confirmed_moves": confirmed,
            "note": "a move counts as confirmed by GPS when both of its sightings matched the same logger",
        }
    else:
        result["transition_error"] = None
        result["transition_error_note"] = "the tracks cover one day, so there is nothing held out"
    result["source"] = "the site's stored tracklets and boxes, its KRTD camera models and the public MEVA GPS truth"
    result["tables"] = report_tables(result)
    result["title"] = f"P3: ground paths and camera transitions on {ctx.settings.site} against GPS"
    result["description"] = ("Ground paths of the site's tracks, projected through its KRTD camera models, scored against the public MEVA GPS "
                             "loggers; transition times scored on moves after the split.")
    result["notes"] = report_notes(result)
    return result


# Below this many held out moves, a median error describes those moves and not the transition model.
FEW_MOVES = 30


def report_notes(result: dict[str, Any]) -> list[str]:
    """What the numbers of one evaluation do not show, worded from the numbers themselves."""
    notes: list[str] = []
    pe = result.get("path_error")
    if pe:
        text = (f"{pe['matched']} of {result['with_ground_path']} ground paths ({pe['matched_share']:.1%}) lie within {pe['match_radius_m']:g} m of a GPS logger, "
                f"and {pe['control_matched_share']:.1%} do with the GPS clock shifted by {pe['control_shift_s']:g} s.")
        # When half or more of the matches would also happen by chance, the error is not path accuracy.
        if pe["matched"] and pe["control_matched_share"] >= 0.5 * pe["matched_share"]:
            text += f" Most matches are therefore by chance, and the median error of {pe['error_m']['median']} m does not yet show path accuracy."
        notes.append(text)
    te = result.get("transition_error")
    if te:
        text = (f"Transition times were learned from {te['learned_moves']} moves and tested on {te['predicted_moves']} of {te['held_out_moves']} held out moves: "
                f"median absolute error {te['abs_error_s']['median']} s. {te['gps_confirmed_moves']} of them were confirmed by GPS; an unconfirmed move may join two different people.")
        if te["predicted_moves"] < FEW_MOVES:
            text += " This is far too few moves to read as an accuracy."
        notes.append(text)
        if te.get("by_pair"):
            w = max(te["by_pair"], key=lambda r: r["median"])
            notes.append(f"The largest error is {w['median']} s, on {w['from_camera']} to {w['to_camera']} ({w['n']} held out moves).")
    notes.append("A move is two sightings that Module 2 gave the same person id on two cameras, so the transition measure depends on Module 2's identities as much as on the transition model.")
    return notes


def report_tables(result: dict[str, Any]) -> list[dict[str, Any]]:
    """The tables the results page shows for one evaluation: path error per camera, then transition error per pair.

    The path table ends with a row for the shifted clock control, so a reader sees at once how many
    matches would happen by chance. A part that was not measured gives no table.
    """
    tables: list[dict[str, Any]] = []
    pe = result.get("path_error")
    if pe:
        cols = ["Camera", "Matched paths", "Median error (m)", "P90 error (m)", "Mean error (m)"]
        rows = [[cam, s["n"], s["median"], s["p90"], s["mean"]] for cam, s in sorted((pe.get("error_m_by_camera") or {}).items())]
        e = pe["error_m"]
        rows.append(["all", e["n"], e["median"], e["p90"], e["mean"]])
        rows.append([f"control, GPS clock shifted {pe['control_shift_s']:g} s", pe["control_matched"], None, None, None])
        tables.append({"title": f"Path error against GPS within {pe['match_radius_m']:g} m", "columns": cols, "rows": rows})
    te = result.get("transition_error")
    if te and te.get("by_pair"):
        cols = ["From camera", "To camera", "Moves", "Median abs error (s)", "P90 abs error (s)", "Bias (s)"]
        rows = [[r["from_camera"], r["to_camera"], r["n"], r["median"], r["p90"], r["bias_s"]] for r in te["by_pair"]]
        tables.append({"title": "Transition time error on held out moves", "columns": cols, "rows": rows})
    return tables
