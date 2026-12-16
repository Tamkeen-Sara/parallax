"""Run the reasoning agent again on every case of a site, writing to the site's current event log.

A site whose event log was archived after a break keeps its old cases in the archived file, and
replay trusts only the records before the break. This script opens each of those cases again with
the configured local model, so the new records sit on the current, intact chain and replay can be
checked on them. Cases closed by the scripted planner are run again too, because they never were
the reasoning agent.

The old case document is kept unchanged under the kind ``case_superseded``. If the new run gets a
new case id, the old case is marked with ``superseded_by`` and the orchestrator suite leaves it
out. The archived log itself is never touched; the break detection it shows is covered by
``tests/test_eventlog.py``.

    python scripts/rerun_site_cases.py --site configs/sites/meva_a.yaml --model qwen3:4b
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path
from typing import Any, Optional

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

log = logging.getLogger("parallax.rerun_cases")


def supersede(store: Any, old: dict[str, Any], new_id: str, reason: str) -> None:
    """Keep the old case as it was, and mark it superseded when the new run has another id."""
    store.put("case_superseded", f"{old['case_id']}@{int(time.time())}", {**old, "superseded_by": new_id, "superseded_reason": reason},
              camera_id=old.get("camera_id"), ts=old.get("footage_ts"))
    if new_id != old["case_id"]:
        store.put("case", old["case_id"], {**old, "superseded_by": new_id, "superseded_reason": reason},
                  camera_id=(old.get("event_snapshot") or {}).get("camera_id"), ts=old.get("footage_ts"), status=old.get("verdict"))


SCRIPTED = "scripted-offline-planner"


def restore(store: Any, old: dict[str, Any]) -> None:
    """Put the old case document back unchanged, after a run that produced no result."""
    store.put("case", old["case_id"], old, camera_id=(old.get("event_snapshot") or {}).get("camera_id"), ts=old.get("footage_ts"),
              status=old.get("verdict"))


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--site", type=Path, required=True)
    ap.add_argument("--model", default=None, help="Override the site's agent model, such as qwen3:4b")
    ap.add_argument("--reason", default="run again on the current event log, after the archived log broke")
    ap.add_argument("--timeout", type=float, default=None, help="Seconds to wait for one model answer (agent.llm_timeout_s)")
    ap.add_argument("--only", nargs="*", default=None, help="Case ids to run again; all cases of the site by default")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    from parallax.core.config import load_settings
    from parallax.core.context import Context
    from parallax.core.schemas import Event
    from parallax.live.runtime import Runtime

    settings = load_settings(args.site)
    if args.model:
        settings.agent.model = args.model
        settings.agent.fallback_model = args.model
    if args.timeout:
        settings.agent.llm_timeout_s = args.timeout
    ctx = Context.from_settings(settings)
    rt = Runtime(ctx)
    clients = [c.name for c in rt.orchestrator.clients]
    log.info("agent_clients %s", clients)
    if not clients or all("scripted" in c for c in clients):
        log.error("no reasoning model is reachable; start the model server first, the scripted planner is never a result")
        return 2
    old_cases = [c for c in ctx.store.query("case", limit=100000, newest_first=False) if not c.get("superseded_by")]
    if args.only:
        old_cases = [c for c in old_cases if c["case_id"] in set(args.only)]
    ctx.log.append("cases_rerun_started", "orchestrator", {"cases": [c["case_id"] for c in old_cases], "model": settings.agent.model, "reason": args.reason})
    done = []
    for old in old_cases:
        t0 = time.time()
        snap = old.get("event_snapshot")
        if snap:
            ev = Event(**snap)
            rt.anomaly.events[ev.event_id] = ev
            case = rt.run_case(event=ev)
        elif old.get("question"):
            case = rt.ask(old["question"])
        else:
            log.warning("case %s has neither an event snapshot nor a question; left as it is", old["case_id"])
            continue
        if case.model == SCRIPTED:
            # The model did not answer in time, so the scripted planner closed the case. That is never a
            # result: the old case goes back as it was and the run stops, since the next case would fare the same.
            restore(ctx.store, old)
            ctx.log.append("cases_rerun_stopped", "orchestrator", {"case_id": old["case_id"], "reason": "the reasoning model did not answer; scripted planner"})
            log.error("case %s fell back to the scripted planner; the old case is restored and the run stops. "
                      "Raise agent.llm_timeout_s (--timeout) or use a faster machine", old["case_id"])
            print(json.dumps(done, indent=1))
            return 3
        supersede(ctx.store, old, case.case_id, args.reason)
        row = {"old_case": old["case_id"], "old_model": old.get("model"), "old_verdict": old.get("verdict"), "new_case": case.case_id,
               "new_model": case.model, "new_verdict": case.verdict.value if case.verdict else None, "seconds": round(time.time() - t0)}
        log.info("case_rerun %s", json.dumps(row))
        done.append(row)
    ctx.log.append("cases_rerun_finished", "orchestrator", {"cases": done})
    print(json.dumps(done, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
