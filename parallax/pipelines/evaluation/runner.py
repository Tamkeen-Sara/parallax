"""The suite runner: one command, every suite.

For each suite the runner resolves the model bundle, imports the evaluator by its dotted path,
calls ``fn(ctx, suite, bundle_dir)``, compares the returned metrics with the suite's pass
marks and compares them with the last recorded run of the production version to detect
regressions. A suite whose data or bundle is missing is marked ``skipped`` with the reason; a
suite whose evaluator crashes is marked ``error``. Neither stops the other suites.

Evaluator contract. An evaluator returns either ``{"metrics": {...}, "details": {...}}`` or a
flat dict of metrics. To skip, it raises ``SkipSuite(reason)`` or returns
``{"skipped": True, "reason": "..."}``. A ``FileNotFoundError`` is also treated as a skip,
because it almost always means a dataset has not been downloaded yet.

Results are written to ``runs/eval/<run_id>/report.json`` and ``report.md``, stored as an
``eval_run`` document and logged to the event log.
"""

from __future__ import annotations

import datetime as dt
import importlib
import json
import math
import os
import re
import subprocess
import time
import traceback
import uuid
from pathlib import Path
from typing import Any, Callable, Optional

from parallax.pipelines.evaluation.metrics import LOWER_IS_BETTER, clean


class SkipSuite(Exception):
    """Raised by an evaluator when its data or model is not available."""


MARK_RE = re.compile(r"^\s*(>=|<=|==|>|<)?\s*([-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?)\s*$")


def parse_mark(mark: Any) -> tuple[str, float]:
    """Parse a pass mark such as ``">=0.85"``, ``"<= 2"`` or ``"==1"``. A bare number means ``>=``."""
    if isinstance(mark, (int, float)) and not isinstance(mark, bool):
        return ">=", float(mark)
    m = MARK_RE.match(str(mark))
    if not m:
        raise ValueError(f"cannot parse pass mark {mark!r}; use '>=x', '<=x' or '==x'")
    return (m.group(1) or ">="), float(m.group(2))


def check_mark(value: Any, mark: Any) -> bool:
    op, target = parse_mark(mark)
    if value is None or not isinstance(value, (int, float)) or (isinstance(value, float) and math.isnan(value)):
        return False
    v = float(value)
    if op == ">=":
        return v >= target - 1e-12
    if op == "<=":
        return v <= target + 1e-12
    if op == ">":
        return v > target
    if op == "<":
        return v < target
    return math.isclose(v, target, rel_tol=1e-9, abs_tol=1e-9)


def lower_is_better(suite: dict[str, Any], metric: str) -> Optional[bool]:
    """Direction of improvement for a metric, or None when it has no direction (an ``==`` mark)."""
    if metric in suite.get("pass_marks", {}):
        op, _ = parse_mark(suite["pass_marks"][metric])
        if op in ("<=", "<"):
            return True
        if op in (">=", ">"):
            return False
        return None
    if metric in suite.get("lower_is_better", []):
        return True
    return metric in LOWER_IS_BETTER


def import_evaluator(path: str) -> Callable[..., dict[str, Any]]:
    mod_name, _, fn_name = path.rpartition(".")
    if not mod_name:
        raise ImportError(f"evaluator '{path}' is not a dotted path to a function")
    mod = importlib.import_module(mod_name)
    fn = getattr(mod, fn_name, None)
    if fn is None:
        raise ImportError(f"module {mod_name} has no function {fn_name}")
    return fn


def _bundle_version(bundle_dir: Optional[Path]) -> Optional[str]:
    if bundle_dir is None:
        return None
    try:
        return json.loads((Path(bundle_dir) / "manifest.json").read_text()).get("version")
    except (OSError, json.JSONDecodeError):
        return None


def resolve_bundle(ctx: Any, suite: dict[str, Any], overrides: Optional[dict[str, Any]] = None) -> Optional[Path]:
    comp = suite.get("component")
    if not comp:
        return None
    key = f"{suite['module']}/{comp}"
    ov = (overrides or {}).get(key)
    if ov is not None:
        p = Path(str(ov))
        if p.exists():
            return p
        return ctx.registry.resolve(suite["module"], comp, str(ov))
    selector = suite.get("selector") or ctx.settings.modules.get(suite["module"], "production")
    return ctx.registry.resolve(suite["module"], comp, selector)


def production_version(ctx: Any, suite: dict[str, Any]) -> Optional[str]:
    comp = suite.get("component")
    if not comp:
        return None
    entry = ctx.registry.list().get(f"{suite['module']}/{comp}") or {}
    return entry.get("production")


def find_baseline(ctx: Any, suite: dict[str, Any], exclude_run: Optional[str] = None) -> Optional[dict[str, Any]]:
    """The most recent non-skipped result of this suite on the production version (or with no bundle)."""
    prod = production_version(ctx, suite)
    if suite.get("component") and prod is None:
        return None
    for run in ctx.store.query("eval_run", limit=200, newest_first=True):
        if run.get("run_id") == exclude_run:
            continue
        for r in run.get("results", []):
            if r.get("suite") != suite["name"] or r.get("status") not in ("pass", "fail"):
                continue
            if r.get("bundle_version") == prod:
                return {"run_id": run.get("run_id"), **r}
    return None


def compute_regressions(suite: dict[str, Any], metrics: dict[str, Any], baseline: Optional[dict[str, Any]]) -> list[dict[str, Any]]:
    if not baseline:
        return []
    tol = float(suite.get("regression_tolerance", 0.01))
    out = []
    names = list(dict.fromkeys(list(suite.get("metrics") or []) + list(suite.get("pass_marks", {}).keys())))
    for m in names:
        new, old = metrics.get(m), (baseline.get("metrics") or {}).get(m)
        if not isinstance(new, (int, float)) or not isinstance(old, (int, float)):
            continue
        direction = lower_is_better(suite, m)
        if direction is None:
            continue
        worse = (new - old) if direction else (old - new)
        if worse > tol:
            out.append({"metric": m, "baseline": old, "value": new, "worse_by": round(worse, 6),
                        "tolerance": tol, "baseline_run": baseline.get("run_id")})
    return out


def run_one(ctx: Any, suite: dict[str, Any], overrides: Optional[dict[str, Any]] = None,
            run_id: Optional[str] = None) -> dict[str, Any]:
    t0 = time.time()
    res: dict[str, Any] = {
        "suite": suite["name"],
        "module": suite["module"],
        "component": suite.get("component"),
        "gate": suite.get("gate", False),
        "evaluator": suite["evaluator"],
        "pass_marks": suite.get("pass_marks", {}),
        "pass_mark_reasons": suite.get("pass_mark_reasons", {}),
    }
    try:
        bundle_dir = resolve_bundle(ctx, suite, overrides)
    except Exception as e:  # a broken registry entry must not stop the run
        bundle_dir = None
        res["bundle_error"] = str(e)
    res["bundle_dir"] = str(bundle_dir) if bundle_dir else None
    res["bundle_version"] = _bundle_version(bundle_dir)
    try:
        fn = import_evaluator(suite["evaluator"])
        out = fn(ctx, suite, bundle_dir) or {}
        if out.get("skipped"):
            raise SkipSuite(out.get("reason", "evaluator skipped the suite"))
    except SkipSuite as e:
        res.update(status="skipped", reason=str(e), metrics={}, seconds=round(time.time() - t0, 3))
        return res
    except FileNotFoundError as e:
        res.update(status="skipped", reason=f"missing file: {e}", metrics={}, seconds=round(time.time() - t0, 3))
        return res
    except Exception as e:
        res.update(status="error", reason=f"{type(e).__name__}: {e}", traceback=traceback.format_exc(limit=5),
                   metrics={}, seconds=round(time.time() - t0, 3))
        return res

    metrics = out.get("metrics") if isinstance(out.get("metrics"), dict) else {
        k: v for k, v in out.items() if isinstance(v, (int, float)) and not isinstance(v, bool)}
    metrics = clean(metrics)
    checks = {}
    for m, mark in suite.get("pass_marks", {}).items():
        val = metrics.get(m)
        checks[m] = {"mark": str(mark), "value": val, "ok": check_mark(val, mark),
                     **({"reason": "metric not reported by the evaluator"} if val is None else {})}
    baseline = find_baseline(ctx, suite, exclude_run=run_id)
    regressions = compute_regressions(suite, metrics, baseline)
    res.update(
        status="pass" if all(c["ok"] for c in checks.values()) else "fail",
        metrics=metrics,
        checks=checks,
        details=clean(out.get("details", {})),
        baseline_run=baseline.get("run_id") if baseline else None,
        # The pinned version's own numbers travel with the result, so the interface can show the
        # change of every metric and not only of those that regressed past the tolerance.
        baseline_version=baseline.get("bundle_version") if baseline else None,
        baseline_metrics=dict(baseline.get("metrics") or {}) if baseline else None,
        regressions=regressions,
        seconds=round(time.time() - t0, 3),
    )
    return res


def _git_commit() -> Optional[str]:
    if os.environ.get("GITHUB_SHA"):
        return os.environ["GITHUB_SHA"]
    try:
        r = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, timeout=5)
        return r.stdout.strip() or None if r.returncode == 0 else None
    except (OSError, subprocess.SubprocessError):
        return None


def runs_root(ctx: Any) -> Path:
    return Path(ctx.settings.store.eventlog_path).parent / "eval"


def summarise(results: list[dict[str, Any]]) -> dict[str, Any]:
    counts = {k: sum(1 for r in results if r["status"] == k) for k in ("pass", "fail", "skipped", "error")}
    n_reg = sum(len(r.get("regressions", [])) for r in results)
    if counts["fail"] or counts["error"] or n_reg:
        overall = "fail"
    elif counts["pass"]:
        overall = "pass"
    else:
        overall = "skipped"
    return {**counts, "regressions": n_reg, "total": len(results), "status": overall}


def _fmt(v: Any) -> str:
    if isinstance(v, float):
        return f"{v:.4f}"
    return "n/a" if v is None else str(v)


def report_markdown(run: dict[str, Any]) -> str:
    s = run["summary"]
    lines = [
        f"# Evaluation run {run['run_id']}",
        "",
        f"Started {run['started_at']} by {run['trigger']}. Overall status: **{s['status']}**.",
        f"Suites: {s['total']} ({s['pass']} passed, {s['fail']} failed, {s['skipped']} skipped, {s['error']} errors). Regressions: {s['regressions']}.",
        "",
        "| Suite | Module | Bundle version | Status | Metrics |",
        "|---|---|---|---|---|",
    ]
    for r in run["results"]:
        mets = ", ".join(f"{k}={_fmt(v)}" for k, v in r.get("metrics", {}).items()) or r.get("reason", "")
        lines.append(f"| {r['suite']} | {r['module']}/{r.get('component') or '-'} | {r.get('bundle_version') or '-'} | {r['status']} | {mets} |")
    lines.append("")
    for r in run["results"]:
        if r.get("checks"):
            lines += [f"## {r['suite']}", "", "| Metric | Value | Pass mark | Result |", "|---|---|---|---|"]
            for m, c in r["checks"].items():
                lines.append(f"| {m} | {_fmt(c['value'])} | {c['mark']} | {'pass' if c['ok'] else 'fail'} |")
            lines.append("")
        if r.get("regressions"):
            lines.append(f"Regressions in {r['suite']} against run {r.get('baseline_run')}:")
            lines.append("")
            for g in r["regressions"]:
                lines.append(f"- {g['metric']}: {_fmt(g['baseline'])} to {_fmt(g['value'])}, worse by {_fmt(g['worse_by'])} (tolerance {g['tolerance']})")
            lines.append("")
        if r["status"] in ("skipped", "error"):
            lines += [f"{r['suite']} was {r['status']}: {r.get('reason', '')}", ""]
    return "\n".join(lines)


def run_suites(ctx: Any, suites: list[dict[str, Any]], bundle_overrides: Optional[dict[str, Any]] = None,
               trigger: str = "manual", run_id: Optional[str] = None, store: bool = True) -> dict[str, Any]:
    """Run suites and record the run. ``bundle_overrides`` maps ``"module/component"`` to a path or registry version."""
    started = dt.datetime.now(dt.timezone.utc)
    run_id = run_id or f"{started.strftime('%Y%m%dT%H%M%SZ')}-{uuid.uuid4().hex[:6]}"
    results = [run_one(ctx, s, bundle_overrides, run_id) for s in suites]
    run = {
        "run_id": run_id,
        "started_at": started.isoformat(),
        "finished_at": dt.datetime.now(dt.timezone.utc).isoformat(),
        "trigger": trigger,
        "git_commit": _git_commit(),
        "overrides": {k: str(v) for k, v in (bundle_overrides or {}).items()},
        "results": results,
        "summary": summarise(results),
    }
    out_dir = runs_root(ctx) / run_id
    out_dir.mkdir(parents=True, exist_ok=True)
    run["report_dir"] = str(out_dir)
    (out_dir / "report.json").write_text(json.dumps(clean(run), indent=2, default=str))
    (out_dir / "report.md").write_text(report_markdown(run))
    if store:
        ctx.store.put("eval_run", run_id, clean(run), ts=started.timestamp(), status=run["summary"]["status"])
    ctx.log.append("eval.run", "evaluation", {
        "run_id": run_id,
        "trigger": trigger,
        "summary": run["summary"],
        "suites": [{"suite": r["suite"], "status": r["status"], "bundle_version": r.get("bundle_version")} for r in results],
    })
    return run
