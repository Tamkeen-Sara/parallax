"""Compare the local reasoning agent with the scripted planner on the same stored events (research question RQ3).

For each sampled event of a site's store the orchestrator runs twice, once with only the local Qwen3 server and
once with only the scripted planner, on a copy of the store so the site's own data is untouched. The report gives
evidential soundness, how often each abstains, how often the two verdicts agree, the time per case, and whether
the closed cases replay exactly from the log. A model that cannot be reached is recorded as an error, never as the
scripted planner's answer. Scripted planner numbers are a baseline, not a result of the agent.

    python scripts/eval/agent_vs_scripted.py --site configs/sites/campus.yaml --events 8
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))


def copy_store(settings, dest: Path) -> None:
    """Point the settings at a copy of the store, event log and a link to the evidence, so nothing in the site changes."""
    dest.mkdir(parents=True, exist_ok=True)
    db = Path(settings.store.url.replace("sqlite:///", ""))
    shutil.copy(db, dest / "parallax.db")
    log = Path(settings.store.eventlog_path)
    shutil.copy(log, dest / "eventlog.jsonl")
    settings.store.url = f"sqlite:///{(dest / 'parallax.db').as_posix()}"
    settings.store.eventlog_path = str(dest / "eventlog.jsonl")
    # Evidence is only read here, so the original folder is used as it is; new files go to the copy.
    settings.store.evidence_dir = str(dest / "evidence")
    (dest / "evidence").mkdir(exist_ok=True)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--site", default="configs/sites/campus.yaml")
    ap.add_argument("--events", type=int, default=8)
    ap.add_argument("--out", default="runs/agent_vs_scripted")
    ap.add_argument("--base-url", default=None, help="Local OpenAI compatible server; the site's agent.base_url when unset")
    ap.add_argument("--model", default=None)
    ap.add_argument("--timeout", type=float, default=900.0, help="Seconds to wait for one model answer; a 4B model on a CPU is slow")
    args = ap.parse_args()

    from parallax.core.config import load_settings
    from parallax.core.context import Context
    from parallax.core.schemas import Event
    from parallax.live.runtime import Runtime
    from parallax.orchestrator.llm import ScriptedPlanner, build_client
    from parallax.pipelines.evaluation import metrics as M

    settings = load_settings(args.site)
    settings.agent.max_seconds = max(settings.agent.max_seconds, args.timeout * 2)
    out = Path(args.out)
    copy_store(settings, out / "store")
    base_url = args.base_url or settings.agent.base_url
    model = args.model or settings.agent.model
    ctx = Context.from_settings(settings)
    rt = Runtime(ctx)
    docs = [d for d in ctx.store.query("event", limit=100000, newest_first=False)]
    step = max(1, len(docs) // max(1, args.events))
    sample = docs[::step][: args.events]
    if not sample:
        raise SystemExit("no events in the store to run the agent on")

    results: dict[str, list[dict]] = {"agent": [], "scripted": []}
    clients = {
        "agent": build_client("openai_compatible", model, base_url, None, data_class=settings.data_class, lab_hosts=settings.agent.lab_hosts, timeout=args.timeout),
        "scripted": ScriptedPlanner(),
    }
    for name, client in clients.items():
        rt.orchestrator.clients = [client]
        for doc in sample:
            ev = Event.model_validate(doc)
            t0 = time.time()
            try:
                case = rt.run_case(event=ev)
                stored = ctx.store.get("case", case.case_id) if case is not None else None
                row = {"event": ev.event_id, "case": getattr(case, "case_id", None), "verdict": getattr(getattr(case, "verdict", None), "value", None),
                       "seconds": round(time.time() - t0, 1), "doc": stored}
            except Exception as e:  # an unreachable model is a result too
                row = {"event": ev.event_id, "error": f"{type(e).__name__}: {e}", "seconds": round(time.time() - t0, 1)}
            results[name].append(row)
            print(name, row.get("verdict") or row.get("error"), row["seconds"], "s", flush=True)

    report: dict = {"site": settings.site, "events": len(sample), "model": model}
    for name, rows in results.items():
        done = [r for r in rows if r.get("doc")]
        cases = [r["doc"] for r in done]
        closed = [c for c in cases if c.get("verdict")]
        report[name] = {
            "cases": len(done), "errors": len(rows) - len(done),
            # A case where the model never answered is closed by the guardrails alone, so it must not count as an agent result.
            "model_unreachable_cases": sum(1 for c in cases if "no reasoning model reachable" in str(c.get("guardrail_notes"))),
            "evidential_soundness": M.evidential_soundness(cases)["evidential_soundness"] if cases else None,
            "insufficient_rate": (sum(1 for c in closed if c["verdict"] == "insufficient") / len(closed)) if closed else None,
            "mean_seconds": round(sum(r["seconds"] for r in rows) / len(rows), 1),
            "verdicts": {v: sum(1 for c in closed if c["verdict"] == v) for v in sorted({c["verdict"] for c in closed})},
        }
        try:
            from parallax.orchestrator.replay import replay_case

            ok = [bool(replay_case(ctx, c["case_id"]).get("ok")) for c in closed]
            report[name]["replay_success_rate"] = (sum(ok) / len(ok)) if ok else None
        except Exception as e:
            report[name]["replay_success_rate"] = f"not measured: {type(e).__name__}: {e}"
    agree = [a["verdict"] == b["verdict"] for a, b in zip(results["agent"], results["scripted"]) if a.get("verdict") and b.get("verdict")]
    report["verdict_agreement"] = (sum(agree) / len(agree)) if agree else None
    report["note"] = "The scripted planner is a baseline. Agent numbers are valid only when errors and model_unreachable_cases are both 0."
    (out / "report.json").write_text(json.dumps(report, indent=1, default=str), encoding="utf-8")
    print(json.dumps(report, indent=1, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
