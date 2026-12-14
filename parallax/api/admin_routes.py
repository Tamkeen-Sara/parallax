"""Read-only administrator endpoints (Phase A U2): the site, its data and jobs, and the audit log.

``/api/admin/site``: what this site is: its data class, time zone, cameras with their recordings,
the perception models it runs, the Module 2 calibration in use (from the newest ``module_loaded``
record, so it is the one actually loaded, not the one configured) and the agent's model.

``/api/admin/data``: the data behind the site: recordings found on disk and their size, the
perception cache, what the store holds, and the Kaggle run records of the project with status.

``/api/admin/audit``: the people's actions in the hash-chained event log (sign ins, account and
role changes, alert decisions and rule changes, corrections, watchlist changes), newest first,
searchable. It is read only: the log cannot be changed through the API.

Recording and cache file names are shown only on a ``public`` site. On a campus site the screens
show counts and sizes, never a folder or file name, because campus file names are not to be shown.
Only site administrators of this site and administrators may call these routes (``auth.ROUTE_ROLES``).
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any, Optional

from fastapi import APIRouter

from parallax.core.context import Context

# Kinds of event log records that are people's actions, by the group the audit screen filters on.
AUDIT_GROUPS: dict[str, tuple[str, ...]] = {
    "sign_in": ("auth.sign_in", "auth.sign_in_failed", "auth.sign_out", "session_end"),
    "accounts": ("auth.user_created", "auth.sign_up", "auth.approved", "auth.status", "auth.reset_issued", "auth.reset_requested", "auth.password_reset"),
    "alerts": ("alert_acknowledged", "alert_resolved", "alert_false_alarm", "alert_feedback", "alert_rule_saved", "alert_rule_deleted", "alert_test_signal"),
    "corrections": ("operator_correction",),
    "watchlist": ("watchlist_added", "watchlist_changed", "watchlist_removed"),
    "notifications": ("push_token_registered", "push_token_removed", "notify_pref_saved"),
}
KIND_GROUP = {k: g for g, kinds in AUDIT_GROUPS.items() for k in kinds}
KAGGLE_RUNS = Path("runs/kaggle")


def _source_kind(source: str) -> str:
    if "://" in source:
        return "stream"
    if Path(source).name == "synthetic":
        return "records only"
    return "file"


def site_details(ctx: Context) -> dict[str, Any]:
    s = ctx.settings
    public = s.data_class == "public"
    cams: dict[str, dict[str, Any]] = {}
    for c in s.cameras:
        kind = _source_kind(c.source)
        cam = cams.setdefault(c.camera_id, {"camera_id": c.camera_id, "name": c.name, "location": c.location, "source": kind, "recordings": 0,
                                            "first": None, "last": None})
        cam["recordings"] += 1
        if c.start_time is not None:
            t = c.start_time.timestamp()
            cam["first"] = t if cam["first"] is None else min(cam["first"], t)
            cam["last"] = t if cam["last"] is None else max(cam["last"], t)
    loaded = None
    for rec in ctx.log.records(kind="module_loaded"):
        if rec.get("actor") == "reid":
            loaded = rec
    cal = (loaded or {}).get("payload", {})
    return {
        "site": s.site,
        "data_class": s.data_class,
        "timezone": s.timezone,
        "records_only": bool(s.cameras) and all(_source_kind(c.source) == "records only" for c in s.cameras),
        "cameras": sorted(cams.values(), key=lambda c: c["camera_id"]),
        "perception": {"detector": s.perception.detector, "pose": s.perception.pose, "sample_fps": s.perception.sample_fps,
                       "cache": bool(s.perception.cache)},
        "calibration": {
            "loaded_at": (loaded or {}).get("ts"),
            "source": cal.get("calibration_source"),
            "values": cal.get("calibration") or {},
            "embedder": cal.get("embedder"),
            "gait": cal.get("gait"),
            "configured_file": Path(s.reid.site_calibration).name if s.reid.site_calibration and public else (bool(s.reid.site_calibration) or None),
        },
        "agent": {"provider": s.agent.provider, "model": s.agent.model, "fallback": s.agent.fallback_model},
    }


def _size(path: str) -> Optional[int]:
    try:
        return os.path.getsize(path)
    except OSError:
        return None


def kaggle_runs(root: Path = KAGGLE_RUNS) -> list[dict[str, Any]]:
    """The run records ``scripts/kaggle_*`` wrote, newest first. Kaggle runs carry public data only."""
    out = []
    for p in sorted(root.glob("*/run.json")) if root.exists() else []:
        try:
            r = json.loads(p.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        code = r.get("code") or {}
        out.append({"name": r.get("name") or p.parent.name, "kernel": r.get("kernel"), "status": r.get("status"), "gpu": bool(r.get("gpu")),
                    "accelerator": r.get("accelerator"), "started_at": r.get("started_at"), "finished_at": r.get("finished_at"),
                    "commit": (r.get("commit") or code.get("commit") or "")[:7] or None, "datasets": r.get("datasets") or [],
                    "inputs": r.get("kernel_sources") or [], "pushes": len(r.get("pushes") or []), "error": (str(r["error"])[:300] if r.get("error") else None)})
    return sorted(out, key=lambda r: -(r["started_at"] or 0))


def data_details(ctx: Context, runs_root: Path = KAGGLE_RUNS) -> dict[str, Any]:
    s = ctx.settings
    public = s.data_class == "public"
    files = [c for c in s.cameras if _source_kind(c.source) == "file"]
    sizes = [_size(c.source) for c in files]
    recordings = {
        "files": len(files),
        "present": sum(x is not None for x in sizes),
        "bytes": sum(x for x in sizes if x is not None),
        "streams": sum(_source_kind(c.source) == "stream" for c in s.cameras),
        "missing": [Path(c.source).name for c, x in zip(files, sizes) if x is None][:20] if public else None,
        "days": sorted({c.start_time.date().isoformat() for c in s.cameras if c.start_time is not None}),
    }
    cache = None
    if s.perception.cache:
        p = Path(s.perception.cache)
        st = p.stat() if p.exists() else None
        cache = {"present": st is not None, "bytes": st.st_size if st else None, "modified": st.st_mtime if st else None,
                 "name": p.name if public else None}
    url = s.store.url
    store = {"backend": url.split(":", 1)[0].split("+", 1)[0], "counts": {k: ctx.store.count(k) for k in ("tracklet", "identity", "event", "alert", "case")}}
    return {"site": s.site, "data_class": s.data_class, "recordings": recordings, "perception_cache": cache, "store": store,
            "kaggle_runs": kaggle_runs(runs_root), "checked_at": time.time()}


def audit_records(ctx: Context, group: Optional[str] = None, q: Optional[str] = None, limit: int = 200) -> dict[str, Any]:
    kinds = set(AUDIT_GROUPS.get(group, ())) if group else set(KIND_GROUP)
    needle = (q or "").strip().lower()
    hits = []
    for rec in ctx.log.records():
        if rec.get("kind") not in kinds:
            continue
        if needle and needle not in json.dumps({k: rec.get(k) for k in ("kind", "actor", "payload")}, default=str).lower():
            continue
        hits.append({"seq": rec.get("seq"), "ts": rec.get("ts"), "kind": rec["kind"], "group": KIND_GROUP[rec["kind"]], "actor": rec.get("actor"),
                     "payload": rec.get("payload") or {}})
    hits.reverse()
    return {"site": ctx.settings.site, "total": len(hits), "records": hits[: max(1, min(limit, 1000))], "groups": list(AUDIT_GROUPS)}


def admin_router(ctx: Context) -> APIRouter:
    r = APIRouter(tags=["admin"])

    @r.get("/api/admin/site")
    def site() -> dict[str, Any]:
        return site_details(ctx)

    @r.get("/api/admin/data")
    def data() -> dict[str, Any]:
        return data_details(ctx)

    @r.get("/api/admin/audit")
    def audit(group: Optional[str] = None, q: Optional[str] = None, limit: int = 200) -> dict[str, Any]:
        return audit_records(ctx, group, q, limit)

    return r
