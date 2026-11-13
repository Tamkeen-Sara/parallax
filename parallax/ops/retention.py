"""Retention: delete old working files, never footage (plan Task 2.5).

Rules come from the nightly config: a folder in the work area and a maximum age. Files older than
that are deleted, except files that a flagged event or a released label still refers to. Before
anything is deleted, every rule folder is checked against the footage roots; a rule that points
at or inside a footage root stops the whole job with an error, so a mistake in the config cannot
delete original footage. Each deleted file is counted and the run is logged.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Iterable, Optional

from parallax.core.footage import FootageGuard, FootageWriteRefused


class RetentionError(RuntimeError):
    pass


def referenced_refs(ctx: Any) -> set[str]:
    """Evidence refs that flagged events and labelled items still need."""
    refs: set[str] = set()
    if ctx is None:
        return refs
    for ev in ctx.store.query("event", limit=1_000_000):
        refs.update(str(r) for r in ev.get("evidence_refs") or [])
    for t in ctx.store.query("tracklet", limit=1_000_000):
        if t.get("thumb_ref"):
            refs.add(str(t["thumb_ref"]))
        refs.update(str(r) for r in t.get("crop_refs") or [])
    return refs


def run_retention(rules: Iterable[dict[str, Any]], footage_roots: Iterable[str | Path] = (), ctx: Any = None,
                  dry_run: bool = False, now: Optional[float] = None) -> dict[str, Any]:
    guard = FootageGuard.for_roots(footage_roots)
    rules = list(rules)
    for r in rules:
        try:
            guard.check_delete(r["path"])
        except FootageWriteRefused as e:
            if ctx is not None:
                ctx.log.append("ops.retention_refused", "ops", {"path": str(r["path"]), "reason": str(e)})
            raise RetentionError(str(e)) from e
    now = time.time() if now is None else now
    keep = referenced_refs(ctx)
    out: dict[str, Any] = {"rules": [], "deleted": 0, "kept_referenced": 0, "bytes_freed": 0, "dry_run": dry_run}
    for r in rules:
        folder = Path(r["path"])
        max_age = float(r["max_age_hours"]) * 3600
        anchor = Path(r.get("refs_relative_to", folder))
        deleted = kept = freed = 0
        if folder.is_dir():
            for f in sorted(folder.rglob("*")):
                if not f.is_file() or now - f.stat().st_mtime < max_age:
                    continue
                guard.check_delete(f)
                try:
                    rel = f.relative_to(anchor).as_posix()
                except ValueError:
                    rel = f.name
                if r.get("keep_referenced", True) and rel in keep:
                    kept += 1
                    continue
                size = f.stat().st_size
                if not dry_run:
                    f.unlink()
                deleted += 1
                freed += size
        out["rules"].append({"path": str(folder), "max_age_hours": r["max_age_hours"], "deleted": deleted, "kept_referenced": kept})
        out["deleted"] += deleted
        out["kept_referenced"] += kept
        out["bytes_freed"] += freed
    if ctx is not None:
        ctx.log.append("ops.retention", "ops", {k: out[k] for k in ("deleted", "kept_referenced", "bytes_freed", "dry_run")})
    return out
