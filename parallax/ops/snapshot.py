"""Store snapshots and restore (plan Task 2.5 and section 8).

A snapshot copies the SQLite store with SQLite's online backup, so it is consistent even while
the platform runs, together with the event log, into a folder in the work area. Restoring copies
a snapshot back over the store and the log; stop the server first. Only the newest ``keep``
snapshots are kept. The production PostgreSQL store is snapshotted with pg_dump by the scheduler
container instead (docker-compose.yml).
"""

from __future__ import annotations

import shutil
import sqlite3
import time
from pathlib import Path
from typing import Any

from parallax.core.footage import FootageGuard


class SnapshotError(RuntimeError):
    pass


def _db_path(settings: Any) -> Path:
    url = settings.store.url
    if not url.startswith("sqlite:///"):
        raise SnapshotError("this snapshot covers SQLite stores; PostgreSQL is snapshotted with pg_dump by the scheduler")
    return Path(url.replace("sqlite:///", ""))


def take_snapshot(settings: Any, out_dir: str | Path, keep: int = 7, ctx: Any = None) -> Path:
    out = FootageGuard.for_roots().check_output(out_dir)
    db = _db_path(settings)
    if not db.exists():
        raise SnapshotError(f"no store at {db}")
    dest = out / time.strftime("%Y%m%d-%H%M%S")
    n = 1
    while dest.exists():
        dest = out / f"{time.strftime('%Y%m%d-%H%M%S')}-{n}"
        n += 1
    dest.mkdir(parents=True)
    src = sqlite3.connect(str(db))
    dst = sqlite3.connect(str(dest / "store.db"))
    try:
        src.backup(dst)
    finally:
        dst.close()
        src.close()
    log = Path(settings.store.eventlog_path)
    if log.exists():
        shutil.copy2(log, dest / "eventlog.jsonl")
    snaps = sorted(p for p in out.iterdir() if p.is_dir())
    for old in snaps[:-keep]:
        shutil.rmtree(old)
    if ctx is not None:
        ctx.log.append("ops.snapshot", "ops", {"snapshot": dest.name, "kept": min(keep, len(snaps))})
    return dest


def restore_snapshot(settings: Any, snapshot_dir: str | Path) -> dict[str, Any]:
    """Copy a snapshot back over the store and the event log. Stop the server first."""
    snap = Path(snapshot_dir)
    if not (snap / "store.db").exists():
        raise SnapshotError(f"{snap} is not a snapshot folder (no store.db)")
    db = _db_path(settings)
    db.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(snap / "store.db", db)
    log = Path(settings.store.eventlog_path)
    if (snap / "eventlog.jsonl").exists():
        shutil.copy2(snap / "eventlog.jsonl", log)
    from parallax.core.eventlog import EventLog

    check = EventLog(log).verify() if log.exists() else {"ok": True}
    return {"restored": snap.name, "log_ok": bool(check.get("ok"))}
