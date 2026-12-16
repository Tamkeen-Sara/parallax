"""Push a finished evaluation run's numbers to a Prometheus Pushgateway.

The live ``/metrics`` route is scraped: it only ever shows what the current server process
holds right now. An evaluation run is not a running server; it happens once, often from the
command line with nobody scraping it, so its numbers are pushed instead and the Pushgateway
holds the last push per job and site until the next run replaces it. This is what the Grafana
"Model quality" dashboard reads, beside the live pipeline's own dashboard.

Regression detection: ``compute_regressions`` in ``runner.py`` already compares a run against
the most recent result of the production bundle version, so ``parallax_eval_suite_regressions``
is live from the first push. It stays at 0 for a suite with no earlier pinned-version result to
compare against (a fresh site, or a bundle just promoted), which is the honest answer and not a
pass; the number only becomes informative once a site has run the same suite more than once
against a pinned bundle, which is what "planned until baselines are pinned" means in practice.
"""

from __future__ import annotations

import urllib.error
import urllib.request
from typing import Any

JOB = "parallax_eval"


def _esc(v: Any) -> str:
    return str(v).replace("\\", "\\\\").replace("\n", "\\n").replace('"', '\\"')


def _num(v: Any) -> str:
    if isinstance(v, bool):
        return "1" if v else "0"
    return repr(float(v)) if isinstance(v, float) else repr(int(v))


def run_metrics_text(run: dict[str, Any], site: str) -> str:
    """Render a finished ``run_suites`` result as Prometheus text for the Pushgateway."""
    lines = [
        "# HELP parallax_eval_suite_pass 1 if the suite passed its pass marks, 0 if it failed.",
        "# TYPE parallax_eval_suite_pass gauge",
        "# HELP parallax_eval_suite_gate 1 if the suite is a release gate.",
        "# TYPE parallax_eval_suite_gate gauge",
        "# HELP parallax_eval_suite_regressions Metrics that regressed past tolerance against the pinned baseline.",
        "# TYPE parallax_eval_suite_regressions gauge",
        "# HELP parallax_eval_suite_seconds Wall time the suite took to run.",
        "# TYPE parallax_eval_suite_seconds gauge",
        "# HELP parallax_eval_metric A reported metric's value, labelled by suite and metric name.",
        "# TYPE parallax_eval_metric gauge",
        "# HELP parallax_eval_run_info 1, with the run id and git commit as labels.",
        "# TYPE parallax_eval_run_info gauge",
    ]
    for r in run.get("results", []):
        if r["status"] in ("skipped", "error"):
            continue
        suite = _esc(r["suite"])
        lines.append(f'parallax_eval_suite_pass{{site="{_esc(site)}",suite="{suite}"}} {_num(r["status"] == "pass")}')
        lines.append(f'parallax_eval_suite_gate{{site="{_esc(site)}",suite="{suite}"}} {_num(bool(r.get("gate")))}')
        lines.append(f'parallax_eval_suite_regressions{{site="{_esc(site)}",suite="{suite}"}} {_num(len(r.get("regressions") or []))}')
        lines.append(f'parallax_eval_suite_seconds{{site="{_esc(site)}",suite="{suite}"}} {_num(r.get("seconds", 0))}')
        for m, v in (r.get("metrics") or {}).items():
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                lines.append(f'parallax_eval_metric{{site="{_esc(site)}",suite="{suite}",metric="{_esc(m)}"}} {_num(v)}')
    commit = run.get("git_commit") or "unknown"
    lines.append(f'parallax_eval_run_info{{site="{_esc(site)}",run_id="{_esc(run["run_id"])}",commit="{_esc(commit)}"}} 1')
    return "\n".join(lines) + "\n"


def push_run(run: dict[str, Any], site: str, gateway_url: str, timeout: float = 5.0) -> None:
    """POST a finished run's numbers to ``gateway_url`` under job ``parallax_eval``, grouped by site.

    Raises on failure rather than swallowing it: a dashboard with stale data from a push that
    silently failed is worse than a run that plainly errors and says the Pushgateway was
    unreachable.
    """
    text = run_metrics_text(run, site)
    url = f"{gateway_url.rstrip('/')}/metrics/job/{JOB}/site/{site}"
    req = urllib.request.Request(url, data=text.encode("utf-8"), method="POST",
                                 headers={"Content-Type": "text/plain; version=0.0.4"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            if resp.status >= 300:
                raise RuntimeError(f"pushgateway at {gateway_url} refused the push: HTTP {resp.status}")
    except urllib.error.URLError as e:
        raise RuntimeError(f"could not reach the pushgateway at {gateway_url}: {e}") from e
