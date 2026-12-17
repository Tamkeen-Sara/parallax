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

import re
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Optional

import yaml

JOB = "parallax_eval"
VERDICTS_FILE = Path("configs/eval_verdicts.yaml")
MARK = re.compile(r"^\s*(>=|<=|==|>|<|=)?\s*([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)\s*$")


def _esc(v: Any) -> str:
    return str(v).replace("\\", "\\\\").replace("\n", "\\n").replace('"', '\\"')


def _num(v: Any) -> str:
    if isinstance(v, bool):
        return "1" if v else "0"
    return repr(float(v)) if isinstance(v, float) else repr(int(v))


def parse_mark(text: Any) -> Optional[tuple[str, float]]:
    """``'>=0.80'`` -> ``('>=', 0.8)``. Anything that is not a number with a comparison -> ``None``."""
    if isinstance(text, (int, float)) and not isinstance(text, bool):
        return ">=", float(text)
    m = MARK.match(str(text or ""))
    if not m:
        return None
    return (m.group(1) or "=="), float(m.group(2))


def load_verdicts(path: Path = VERDICTS_FILE) -> dict[tuple[str, str, str], dict]:
    """``(site, suite, metric) -> verdict entry``, from the file the verdict page writes."""
    if not path.exists():
        return {}
    doc = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    return {(v["site"], v["suite"], v["metric"]): v for v in doc.get("verdicts") or []}


def run_metrics_text(run: dict[str, Any], site: str, verdicts: Optional[dict] = None) -> str:
    """Render a finished ``run_suites`` result as Prometheus text for the Pushgateway.

    Besides whether each suite passed, this carries what the Model quality dashboard and its
    alert rules read: each metric's own pass mark, and the reviewer's verdict on it (from
    ``configs/eval_verdicts.yaml``, set on the verdict page), which overrides the automatic
    pass or fail on the dashboard but never changes what is stored here as the automatic result.
    """
    verdicts = load_verdicts() if verdicts is None else verdicts
    lines = [
        "# HELP parallax_eval_suite_pass 1 if the suite passed its pass marks, 0 if it failed.",
        "# TYPE parallax_eval_suite_pass gauge",
        "# HELP parallax_eval_suite_gate 1 if the suite is a release gate.",
        "# TYPE parallax_eval_suite_gate gauge",
        "# HELP parallax_eval_suite_state 1 for the state (pass, fail, skipped, error) of the last run.",
        "# TYPE parallax_eval_suite_state gauge",
        "# HELP parallax_eval_suite_regressions Metrics that regressed past tolerance against the pinned baseline.",
        "# TYPE parallax_eval_suite_regressions gauge",
        "# HELP parallax_eval_regressions Alias of parallax_eval_suite_regressions, labelled by module for the alert rules.",
        "# TYPE parallax_eval_regressions gauge",
        "# HELP parallax_eval_suite_seconds Wall time the suite took to run.",
        "# TYPE parallax_eval_suite_seconds gauge",
        "# HELP parallax_eval_metric A reported metric's value, labelled by suite and metric name.",
        "# TYPE parallax_eval_metric gauge",
        "# HELP parallax_eval_check_ok 1 when the automatic pass mark check is met.",
        "# TYPE parallax_eval_check_ok gauge",
        "# HELP parallax_eval_pass_mark Benchmark value of the pass mark, with its comparison as a label.",
        "# TYPE parallax_eval_pass_mark gauge",
        "# HELP parallax_eval_verdict_ok Reviewer verdict: 1 pass, 0 fail.",
        "# TYPE parallax_eval_verdict_ok gauge",
        "# HELP parallax_eval_verdict_value Metric value the reviewer judged.",
        "# TYPE parallax_eval_verdict_value gauge",
        "# HELP parallax_eval_verdict_info Reviewer verdict, reason, reviewer and date.",
        "# TYPE parallax_eval_verdict_info gauge",
        "# HELP parallax_eval_scored_timestamp_seconds When this suite was last scored.",
        "# TYPE parallax_eval_scored_timestamp_seconds gauge",
        "# HELP parallax_eval_run_info 1, with the run id and git commit as labels.",
        "# TYPE parallax_eval_run_info gauge",
    ]
    finished = run.get("finished_at")
    finished_ts = None
    if finished:
        from datetime import datetime
        finished_ts = datetime.fromisoformat(finished).timestamp()
    for r in run.get("results", []):
        suite = _esc(r["suite"])
        module = _esc(r.get("module") or "other")
        lines.append(f'parallax_eval_suite_state{{site="{_esc(site)}",suite="{suite}",module="{module}",state="{_esc(r["status"])}"}} 1')
        if r["status"] in ("skipped", "error"):
            continue
        lines.append(f'parallax_eval_suite_pass{{site="{_esc(site)}",suite="{suite}"}} {_num(r["status"] == "pass")}')
        lines.append(f'parallax_eval_suite_gate{{site="{_esc(site)}",suite="{suite}"}} {_num(bool(r.get("gate")))}')
        n_regressions = len(r.get("regressions") or [])
        lines.append(f'parallax_eval_suite_regressions{{site="{_esc(site)}",suite="{suite}"}} {_num(n_regressions)}')
        lines.append(f'parallax_eval_regressions{{site="{_esc(site)}",suite="{suite}",module="{module}"}} {_num(n_regressions)}')
        lines.append(f'parallax_eval_suite_seconds{{site="{_esc(site)}",suite="{suite}"}} {_num(r.get("seconds", 0))}')
        for m, v in (r.get("metrics") or {}).items():
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                lines.append(f'parallax_eval_metric{{site="{_esc(site)}",suite="{suite}",metric="{_esc(m)}"}} {_num(v)}')
        for m, c in (r.get("checks") or {}).items():
            mm = _esc(m)
            lines.append(f'parallax_eval_check_ok{{site="{_esc(site)}",suite="{suite}",metric="{mm}",module="{module}"}} {_num(bool(c.get("ok")))}')
            mark = parse_mark(c.get("mark"))
            if mark:
                op, mv = mark
                lines.append(f'parallax_eval_pass_mark{{site="{_esc(site)}",suite="{suite}",metric="{mm}",module="{module}",op="{_esc(op)}"}} {_num(mv)}')
        for m, text in (r.get("pass_marks") or {}).items():
            if m in (r.get("checks") or {}):
                continue  # already published above, with the value actually scored
            mark = parse_mark(text)
            if mark:
                op, mv = mark
                lines.append(f'parallax_eval_pass_mark{{site="{_esc(site)}",suite="{suite}",metric="{_esc(m)}",module="{module}",op="{_esc(op)}"}} {_num(mv)}')
        for (vs, vsuite, vmetric), v in verdicts.items():
            if vs != site or vsuite != r["suite"]:
                continue
            verdict = str(v.get("verdict", "")).lower()
            if verdict not in ("pass", "fail"):
                continue
            vm = _esc(vmetric)
            lines.append(f'parallax_eval_verdict_ok{{site="{_esc(site)}",suite="{suite}",metric="{vm}",module="{module}"}} {_num(verdict == "pass")}')
            if isinstance(v.get("value_at_review"), (int, float)) and not isinstance(v.get("value_at_review"), bool):
                lines.append(f'parallax_eval_verdict_value{{site="{_esc(site)}",suite="{suite}",metric="{vm}",module="{module}"}} {_num(float(v["value_at_review"]))}')
            lines.append(
                f'parallax_eval_verdict_info{{site="{_esc(site)}",suite="{suite}",metric="{vm}",module="{module}",'
                f'verdict="{_esc(verdict)}",reason="{_esc(v.get("reason") or "")}",by="{_esc(v.get("by") or "")}",date="{_esc(v.get("date") or "")}"}} 1'
            )
        if finished_ts is not None:
            lines.append(f'parallax_eval_scored_timestamp_seconds{{site="{_esc(site)}",suite="{suite}",module="{module}"}} {_num(finished_ts)}')
    commit = run.get("git_commit") or "unknown"
    lines.append(f'parallax_eval_run_info{{site="{_esc(site)}",run_id="{_esc(run["run_id"])}",commit="{_esc(commit)}"}} 1')
    return "\n".join(lines) + "\n"


COVERAGE_JOB = "parallax_coverage"


def coverage_metrics_text(xml_path: Path, commit: str = "unknown") -> str:
    """Render a ``coverage.py`` Cobertura XML report (``--cov-report=xml``) as Prometheus text.

    Read straight from the XML's own root attributes, not recomputed, so the pushed number is
    exactly what the test run measured.
    """
    import xml.etree.ElementTree as ET

    root = ET.parse(xml_path).getroot()
    rate = float(root.get("line-rate", 0.0)) * 100.0
    covered = int(root.get("lines-covered", 0))
    valid = int(root.get("lines-valid", 0))
    lines = [
        "# HELP parallax_test_coverage_percent Line coverage of the parallax package, last measured run.",
        "# TYPE parallax_test_coverage_percent gauge",
        f'parallax_test_coverage_percent{{commit="{_esc(commit)}"}} {_num(round(rate, 2))}',
        "# HELP parallax_test_coverage_lines_covered Statements covered in the last measured run.",
        "# TYPE parallax_test_coverage_lines_covered gauge",
        f'parallax_test_coverage_lines_covered{{commit="{_esc(commit)}"}} {_num(covered)}',
        "# HELP parallax_test_coverage_lines_total Statements measured in the last measured run.",
        "# TYPE parallax_test_coverage_lines_total gauge",
        f'parallax_test_coverage_lines_total{{commit="{_esc(commit)}"}} {_num(valid)}',
    ]
    return "\n".join(lines) + "\n"


def push_coverage(xml_path: Path, gateway_url: str, commit: str = "unknown", timeout: float = 5.0) -> None:
    """POST the coverage report at ``xml_path`` to ``gateway_url`` under job ``parallax_coverage``.

    One group for the whole repository (there is one coverage run, not one per suite), so a later
    push always replaces the earlier one rather than accumulating stale series.
    """
    text = coverage_metrics_text(xml_path, commit=commit)
    url = f"{gateway_url.rstrip('/')}/metrics/job/{COVERAGE_JOB}"
    req = urllib.request.Request(url, data=text.encode("utf-8"), method="POST",
                                 headers={"Content-Type": "text/plain; version=0.0.4"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            if resp.status >= 300:
                raise RuntimeError(f"pushgateway at {gateway_url} refused the coverage push: HTTP {resp.status}")
    except urllib.error.URLError as e:
        raise RuntimeError(f"could not reach the pushgateway at {gateway_url}: {e}") from e


def push_run(run: dict[str, Any], site: str, gateway_url: str, timeout: float = 5.0) -> None:
    """POST a finished run's numbers to ``gateway_url`` under job ``parallax_eval``, grouped by site
    and suite.

    One group per suite, not one group for the whole site: a suite left out of this run (a
    different suite selection next time, or one that errored before it could be scored) must keep
    its own last published numbers, not have them erased by a push that never mentioned it.

    Raises on failure rather than swallowing it: a dashboard with stale data from a push that
    silently failed is worse than a run that plainly errors and says the Pushgateway was
    unreachable.
    """
    verdicts = load_verdicts()
    for r in run.get("results", []):
        one = {k: v for k, v in run.items() if k != "results"}
        one["results"] = [r]
        text = run_metrics_text(one, site, verdicts=verdicts)
        url = f"{gateway_url.rstrip('/')}/metrics/job/{JOB}/site/{site}/suite/{r['suite']}"
        req = urllib.request.Request(url, data=text.encode("utf-8"), method="POST",
                                     headers={"Content-Type": "text/plain; version=0.0.4"})
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                if resp.status >= 300:
                    raise RuntimeError(f"pushgateway at {gateway_url} refused the push: HTTP {resp.status}")
        except urllib.error.URLError as e:
            raise RuntimeError(f"could not reach the pushgateway at {gateway_url}: {e}") from e
