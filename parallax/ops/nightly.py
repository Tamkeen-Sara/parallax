"""The nightly scheduler (plan Task 2.5): index refresh, pre-screen, queue, snapshot, retention.

Jobs and their settings come from a YAML file (``configs/ops/nightly.yaml``). ``run_nightly``
runs them in order once; each job's start, end, outcome and duration are written to the event
log, and a failed job is logged and does not stop the ones after it. ``schedule`` waits for the
configured time each day and runs the jobs; the scheduler container in docker-compose.yml runs it.
"""

from __future__ import annotations

import datetime as dt
import time
import traceback
from pathlib import Path
from typing import Any, Callable, Optional

import yaml

JOBS = ("index", "prescreen", "queue", "snapshot", "retention")


def load_config(path: str | Path) -> dict[str, Any]:
    cfg = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    unknown = [j for j in cfg.get("jobs", []) if j not in JOBS]
    if unknown:
        raise ValueError(f"unknown nightly jobs {unknown}; known jobs are {JOBS}")
    return cfg


def _job_fns(cfg: dict[str, Any], ctx: Any) -> dict[str, Callable[[], Any]]:
    from parallax.ops.retention import run_retention
    from parallax.ops.snapshot import take_snapshot

    footage = cfg.get("footage_root")
    work = Path(cfg.get("work_dir", "runs/work"))

    def index() -> Any:
        from parallax.pipelines.data.footage_index import build_footage_index, load_clock_offsets

        offsets = cfg.get("clock_offsets")
        return build_footage_index(footage, work / "index", cameras=cfg.get("cameras"), resolver=cfg.get("resolver"),
                                   clock_offsets=load_clock_offsets(offsets) if offsets and Path(offsets).exists() else None,
                                   ctx=ctx)["counts"]

    def prescreen() -> Any:
        from parallax.pipelines.data.prescreen import run_prescreen

        s = run_prescreen(work / "index", footage, work, cfg.get("prescreen") or {}, max_videos=cfg.get("prescreen_max_videos"), ctx=ctx)
        return {k: s[k] for k in ("screened_now", "skipped_finished", "remaining")}

    def queue() -> Any:
        from parallax.pipelines.annotation.queue import QueueError, build_queue
        from parallax.pipelines.annotation.spec import load_spec

        q = cfg.get("queue") or {}
        specs = [load_spec(Path("configs/annotation/tasks") / f"{t}.yaml") for t in q.get("tasks", [])]
        try:
            return build_queue(ctx, specs, int(q.get("size", 100)), int(time.time()) % 100000, "nightly")["counts"]
        except QueueError as e:
            return {"skipped": str(e)}

    def snapshot() -> Any:
        return str(take_snapshot(ctx.settings, work / "snapshots", int(cfg.get("snapshots_keep", 7)), ctx))

    def retention() -> Any:
        return run_retention(cfg.get("retention") or [], [footage] if footage else [], ctx)["deleted"]

    return {"index": index, "prescreen": prescreen, "queue": queue, "snapshot": snapshot, "retention": retention}


def run_nightly(cfg: dict[str, Any], ctx: Any, fns: Optional[dict[str, Callable[[], Any]]] = None) -> list[dict[str, Any]]:
    fns = fns or _job_fns(cfg, ctx)
    results = []
    for job in cfg.get("jobs", []):
        t0 = time.time()
        ctx.log.append("ops.job_started", "scheduler", {"job": job})
        try:
            out = fns[job]()
            rec = {"job": job, "ok": True, "result": out}
        except Exception as e:  # A failed job is reported and the night goes on.
            rec = {"job": job, "ok": False, "error": f"{type(e).__name__}: {e}", "trace": traceback.format_exc(limit=3)}
        rec["seconds"] = round(time.time() - t0, 2)
        ctx.log.append("ops.job_finished", "scheduler", {k: v for k, v in rec.items() if k != "trace"} | {"result": str(rec.get("result", ""))[:300]})
        results.append(rec)
    return results


def seconds_until(at: str, now: Optional[dt.datetime] = None) -> float:
    now = now or dt.datetime.now()
    hh, mm = (int(x) for x in at.split(":"))
    target = now.replace(hour=hh, minute=mm, second=0, microsecond=0)
    if target <= now:
        target += dt.timedelta(days=1)
    return (target - now).total_seconds()


def schedule(cfg: dict[str, Any], ctx: Any, at: str = "02:00") -> None:  # pragma: no cover  (runs forever)
    while True:
        time.sleep(seconds_until(at))
        run_nightly(cfg, ctx)
