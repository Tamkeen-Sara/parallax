"""Publish one evaluation report to the Pushgateway, one group per site and suite.

A suite that was scored replaces its own group. A suite that was skipped or crashed updates only
its state, so the last real score stays visible next to the fact that it was not measured again.

Usage: python scripts/eval_publish.py <report.json> <site> <gateway>
Example: python scripts/eval_publish.py results/meva_a/report.json meva_a localhost:9091
"""
import json
import sys
from datetime import datetime

from prometheus_client import CollectorRegistry, Gauge, push_to_gateway, pushadd_to_gateway

STATES = ("pass", "fail", "skipped", "error")


def publish(report_path: str, site: str, gateway: str) -> int:
    with open(report_path, encoding="utf-8") as f:
        run = json.load(f)
    finished = datetime.fromisoformat(run["finished_at"]).timestamp()
    for r in run["results"]:
        reg = CollectorRegistry()
        state = Gauge("parallax_eval_suite_state", "1 for the state of the last run", ["state"], registry=reg)
        for s in STATES:
            state.labels(s).set(int(r["status"] == s))
        scored = r["status"] in ("pass", "fail")
        if scored:
            value = Gauge("parallax_eval_metric", "Value of one metric", ["metric"], registry=reg)
            ok = Gauge("parallax_eval_check_ok", "1 when the pass mark is met", ["metric"], registry=reg)
            info = Gauge(
                "parallax_eval_run_info", "Run that produced the score", ["run_id", "commit", "version"], registry=reg
            )
            for name, v in r["metrics"].items():
                if isinstance(v, (int, float)):
                    value.labels(name).set(v)
            for name, c in r.get("checks", {}).items():
                ok.labels(name).set(int(c["ok"]))
            info.labels(
                run["run_id"], (run.get("git_commit") or "unknown")[:7], r.get("bundle_version") or "none"
            ).set(1)
            Gauge("parallax_eval_regressions", "Metrics worse than the baseline", registry=reg).set(
                len(r.get("regressions") or [])
            )
            Gauge(
                "parallax_eval_scored_timestamp_seconds", "When this suite was last scored", registry=reg
            ).set(finished)
        send = push_to_gateway if scored else pushadd_to_gateway
        send(gateway, job="parallax_eval", registry=reg, grouping_key={"site": site, "suite": r["suite"]})
    return len(run["results"])


if __name__ == "__main__":
    if len(sys.argv) != 4:
        print(__doc__)
        sys.exit(2)
    print(publish(*sys.argv[1:4]), "suites published")
