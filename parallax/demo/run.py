"""Demo orchestration: footage, site calibration and a headless end-to-end run."""

from __future__ import annotations

import datetime as _dt
import json
import shutil
from pathlib import Path
from typing import Any, Optional

from parallax.core.config import Settings, load_settings
from parallax.core.context import Context


KEPT_ON_RESET = ("user",)


def reset_store(settings: Settings) -> None:
    """Delete the run's store, evidence and event log. The artifact registry and accounts are kept.

    Replaying the footage from the start should not sign everyone out for good, so account
    documents are read first and written back into the new store. Sessions are not kept.
    """
    s = settings.store
    kept: list[tuple[str, dict]] = []
    db = Path(s.url.replace("sqlite:///", "")) if s.url.startswith("sqlite:///") else None
    if db is not None and db.exists():
        from parallax.core.store import Store

        old = Store(s.url, s.evidence_dir)
        kept = [(k, d) for k in KEPT_ON_RESET for d in old.query(k, limit=1_000_000)]
        old.engine.dispose()
    if db is not None:
        db.unlink(missing_ok=True)
    shutil.rmtree(s.evidence_dir, ignore_errors=True)
    Path(s.eventlog_path).unlink(missing_ok=True)
    if kept:
        from parallax.core.store import Store

        new = Store(s.url, s.evidence_dir)
        for kind, doc in kept:
            new.put(kind, doc["pseudonym"], doc, ts=doc.get("created_at"), status=doc.get("status"))
        new.engine.dispose()


def ensure_footage(settings: Settings) -> list[str]:
    missing = [c.source for c in settings.cameras if "://" not in c.source and not Path(c.source).exists()]
    if missing and all("data/demo/videos" in m for m in missing):
        from parallax.demo.synthetic import generate

        generate(Path(missing[0]).parent)
        return missing
    if missing:
        raise FileNotFoundError(f"missing footage: {missing[:3]}")
    return []


def calibrate_site(site: str, calibration_days: int = 1, out: Optional[str] = None) -> dict[str, Any]:
    """Run Module 2 headless over the first ``calibration_days`` recording days, which must carry
    ground truth, and write the site calibration file. Later days are left for testing."""
    from parallax.modules.reid.calibrate import calibrate, save
    from parallax.live.runtime import Runtime

    import tempfile

    settings = load_settings(site)
    ensure_footage(settings)
    # A new, empty store for every calibration. A fixed folder could keep an earlier calibration's
    # store when its database file was still open (Windows refuses the delete), and that store's
    # tracklets would then be recognised as footage already seen.
    Path("runs").mkdir(exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix="_calibration_", dir="runs"))
    settings.store.url = f"sqlite:///{tmp}/p.db"
    settings.store.evidence_dir = str(tmp / "evidence")
    settings.store.eventlog_path = str(tmp / "log.jsonl")
    settings.live.realtime = False
    target = out or settings.reid.site_calibration or "runs/calibration/site.json"
    settings.reid.site_calibration = None
    ctx = Context.from_settings(settings)
    rt = Runtime(ctx)
    sessions = rt.sessions()[:calibration_days]
    settings.cameras = [c for s in sessions for c in s]
    collected = []
    rt.reid.listeners.append(collected.append)
    rt.run()
    cal = calibrate(rt.reid.gallery, collected)
    cal["embedder"] = rt.reid.embedder.name
    cal["gait"] = rt.reid.gait.name
    cal["calibrated_on"] = sorted({_dt.datetime.fromtimestamp(t.record.start_ts).strftime("%Y-%m-%d") for t in collected})
    cal["tracklets"] = len(collected)
    save(cal, target)
    rt.stop()
    ctx.store.engine.dispose()
    shutil.rmtree(tmp, ignore_errors=True)
    return {"path": target, **cal}


def run_demo(site: str, reset: bool = True, questions: Optional[list[str]] = None) -> dict[str, Any]:
    """Headless end-to-end run: footage, calibration if missing, live pipeline, agent cases,
    sample operator questions, and the multi-camera identity evaluation suite."""
    from parallax.live.digest import run_digest
    from parallax.live.runtime import Runtime
    from parallax.orchestrator.replay import replay_case

    settings = load_settings(site)
    ensure_footage(settings)
    if settings.reid.site_calibration and not Path(settings.reid.site_calibration).exists():
        calibrate_site(site)
    if reset:
        reset_store(settings)
    settings.live.realtime = False
    ctx = Context.from_settings(settings)
    rt = Runtime(ctx)
    rt.run()
    rt.drain_cases()
    for q in questions or ["Where did P2 go?", "Find a person in a yellow shirt with brown trousers", "Who left the bag on camera 2?"]:
        rt.ask(q)
    cases = ctx.store.query("case", newest_first=False)
    replays = [replay_case(ctx, c["case_id"], rt.orchestrator) for c in cases]
    from parallax.pipelines.evaluation import load_suites, run_suites

    suites = [s for s in load_suites() if s.get("name") in ("mtmc-identity-demo", "orchestrator-soundness", "live-monitors")]
    run = run_suites(ctx, suites) if suites else None
    return {
        "metrics": rt.live_metrics(),
        "events": ctx.store.query("event", newest_first=False),
        "cases": cases,
        "replays": replays,
        "eval": run,
        "log": ctx.log.verify(),
        "identities": len([d for d in ctx.store.query("identity") if not d.get("merged_into")]),
        "digest": run_digest(ctx.store),
    }


def summary_text(res: dict[str, Any]) -> str:
    m = res["metrics"]
    lines = [
        f"Frames processed: {sum(m['frames'].values())} across {len(m['frames'])} cameras; mean latency {m['latency_ms'].get('total', 0):.1f} ms per frame.",
        f"Identities: {res['identities']}. Re-ID verdicts: {m['reid'].get('known', 0)} known, {m['reid'].get('unknown', 0)} new, {m['reid'].get('ambiguous', 0)} ambiguous.",
        f"Cascade: {m['tier_counts'].get('tier1', 0)} Tier 1 flags, {m['tier_counts'].get('confirmed', 0)} confirmed at Tier 2, {m['tier_counts'].get('escalated', 0)} escalated, {m['tier_counts'].get('tier3', 0)} agent cases, {m['tier_counts'].get('alerts', 0)} alerts.",
    ]
    for c in res["cases"]:
        what = c.get("question") or (c.get("event_snapshot") or {}).get("kind", "event")
        lines.append(f"Case {c['case_id']} ({what}): {c['verdict']}{' / ' + c['severity'] if c.get('severity') else ''}, {len(c['explanation'])} cited sentence{'s' if len(c['explanation']) != 1 else ''}, model {c['model']}.")
    ok = sum(1 for r in res["replays"] if r.get("ok"))
    lines.append(f"Replay from the log: {ok} of {len(res['replays'])} cases reproduced exactly. Log chain valid: {res['log']['ok']} ({res['log']['records']} records).")
    if res.get("digest"):
        d = res["digest"]
        lines.append(f"Run digest: {d['events']} events {d['event_digest'][:16]}, {d['tracklets']} tracklets {d['identity_digest'][:16]}.")
    if res.get("eval"):
        for r in res["eval"].get("results", []):
            mets = {k: v for k, v in (r.get("metrics") or {}).items() if isinstance(v, (int, float)) and v == v}
            shown = ", ".join(f"{k} {v:.3f}" for k, v in list(mets.items())[:7])
            lines.append(f"Suite {r.get('suite')}: {r.get('status')}{' (' + shown + ')' if shown else ''}.")
    return "\n".join(lines)


def save_report(res: dict[str, Any], path: str = "runs/demo/report.json") -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps({k: v for k, v in res.items() if k != "events"}, indent=2, default=str))
    return p
