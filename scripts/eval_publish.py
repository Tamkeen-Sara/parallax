"""Publish one evaluation report to the Pushgateway, one group per site and suite.

A suite that was scored replaces its own group. A suite that was skipped or crashed updates only
its state, so the last real score stays visible next to the fact that it was not measured again.

Besides each metric's value it publishes:
- the benchmark (pass mark) as a number, with its comparison (>=, <=) as a label;
- the module of the suite, from configs/suites/*.yaml;
- the reviewer verdict for the metric, from configs/eval_verdicts.yaml (set it with
  scripts/eval_verdict.py). A verdict stays until a person changes it, whatever later runs show.

It reads either file:
- runs/eval/<run_id>/report.json, the full report of one run;
- results/eval_<site>.json, the summary kept in git. This has no regression list, so
  parallax_eval_regressions is not published from it.

Usage: python scripts/eval_publish.py <report file> <site> <gateway>
Example: python scripts/eval_publish.py results/eval_meva_a.json meva_a localhost:9091
"""
import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

import yaml
from prometheus_client import CollectorRegistry, Gauge, push_to_gateway, pushadd_to_gateway

STATES = ("pass", "fail", "skipped", "error")
SUITES_DIR = Path("configs/suites")
VERDICTS_FILE = Path("configs/eval_verdicts.yaml")
MARK = re.compile(r"^\s*(>=|<=|==|>|<|=)?\s*([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)\s*$")


def parse_mark(text):
    """'>=0.80' -> ('>=', 0.8). Anything that is not a number with a comparison -> None."""
    if isinstance(text, (int, float)) and not isinstance(text, bool):
        return ">=", float(text)
    m = MARK.match(str(text or ""))
    if not m:
        return None
    return (m.group(1) or "=="), float(m.group(2))


def load_suites(folder: Path = SUITES_DIR) -> dict:
    """Suite name -> {'module': ..., 'pass_marks': {...}} from the suite YAML files."""
    out = {}
    for p in sorted(folder.glob("*.yaml")) if folder.exists() else []:
        try:
            s = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
        except yaml.YAMLError:
            continue
        name = s.get("name") or p.stem.replace("_", "-")
        info = {"module": s.get("module") or "other", "pass_marks": s.get("pass_marks") or {}}
        out[name] = info
        out.setdefault(p.stem, info)
    return out


def load_verdicts(path: Path = VERDICTS_FILE) -> dict:
    """(site, suite, metric) -> verdict entry."""
    if not path.exists():
        return {}
    doc = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    return {(v["site"], v["suite"], v["metric"]): v for v in doc.get("verdicts") or []}


def from_results_file(doc: dict) -> dict:
    """Turn a results/eval_<site>.json summary into the shape of report.json."""
    run_id = doc["run_id"]
    started = datetime.strptime(run_id[:16], "%Y%m%dT%H%M%SZ").replace(tzinfo=timezone.utc)
    match = re.search(r"commit (\w+)", doc.get("source") or "")
    suites: dict[str, dict] = {}
    for table in doc["tables"]:
        col = {name: i for i, name in enumerate(table["columns"])}
        for row in table["rows"]:
            name = row[col["Suite"]]
            s = suites.setdefault(
                name, {"suite": name, "metrics": {}, "checks": {}, "marks": {}, "bundle_version": None}
            )
            metric, value, result = row[col["Metric"]], row[col["Value"]], row[col["Result"]]
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                s["metrics"][metric] = value
            if result in ("pass", "fail"):
                s["checks"][metric] = {"ok": result == "pass"}
                if "Pass mark" in col:
                    s["marks"][metric] = row[col["Pass mark"]]
            bundle = row[col["Bundle version"]] if "Bundle version" in col else None
            if bundle and bundle != "no bundle" and not s["bundle_version"]:
                s["bundle_version"] = bundle
    for s in suites.values():
        s["status"] = "fail" if any(not c["ok"] for c in s["checks"].values()) else "pass"
    return {
        "run_id": run_id,
        "finished_at": started.isoformat(),
        "git_commit": match.group(1) if match else None,
        "results": list(suites.values()),
    }


def load(path: str) -> dict:
    with open(path, encoding="utf-8") as f:
        doc = json.load(f)
    return from_results_file(doc) if "tables" in doc and "results" not in doc else doc


def marks_for(r: dict, suite_info: dict) -> dict:
    """Metric -> (op, value): the mark recorded with the run first, else the suite file."""
    marks = {}
    for metric, text in {**(suite_info.get("pass_marks") or {}), **(r.get("pass_marks") or {})}.items():
        if parse_mark(text):
            marks[metric] = parse_mark(text)
    for metric, c in (r.get("checks") or {}).items():
        for key in ("mark", "pass_mark", "threshold"):
            if isinstance(c, dict) and parse_mark(c.get(key)):
                marks[metric] = parse_mark(c.get(key))
    for metric, text in (r.get("marks") or {}).items():
        if parse_mark(text):
            marks[metric] = parse_mark(text)
    return marks


def publish(report_path: str, site: str, gateway: str) -> int:
    run = load(report_path)
    suites = load_suites()
    verdicts = load_verdicts()
    finished = datetime.fromisoformat(run["finished_at"]).timestamp()
    for r in run["results"]:
        info_s = suites.get(r["suite"], {"module": "other", "pass_marks": {}})
        module = r.get("module") or info_s["module"]
        reg = CollectorRegistry()
        state = Gauge("parallax_eval_suite_state", "1 for the state of the last run", ["state", "module"], registry=reg)
        for s in STATES:
            state.labels(s, module).set(int(r["status"] == s))
        scored = r["status"] in ("pass", "fail")
        if scored:
            lbl = ["metric", "module"]
            value = Gauge("parallax_eval_metric", "Value of one metric", lbl, registry=reg)
            ok = Gauge("parallax_eval_check_ok", "1 when the automatic pass mark check is met", lbl, registry=reg)
            mark = Gauge("parallax_eval_pass_mark", "Benchmark value of the pass mark", lbl + ["op"], registry=reg)
            v_ok = Gauge("parallax_eval_verdict_ok", "Reviewer verdict: 1 pass, 0 fail", lbl, registry=reg)
            v_val = Gauge("parallax_eval_verdict_value", "Metric value the reviewer judged", lbl, registry=reg)
            v_info = Gauge(
                "parallax_eval_verdict_info", "Reviewer verdict, reason, reviewer and date",
                lbl + ["verdict", "reason", "by", "date"], registry=reg,
            )
            info = Gauge(
                "parallax_eval_run_info", "Run that produced the score",
                ["run_id", "commit", "version", "module"], registry=reg,
            )
            for name, v in r["metrics"].items():
                if isinstance(v, (int, float)) and not isinstance(v, bool):
                    value.labels(name, module).set(v)
            for name, c in (r.get("checks") or {}).items():
                ok.labels(name, module).set(int(c["ok"]))
            for name, (op, mv) in marks_for(r, info_s).items():
                mark.labels(name, module, op).set(mv)
            for (vs, vsuite, vmetric), v in verdicts.items():
                if vs != site or vsuite != r["suite"]:
                    continue
                verdict = str(v.get("verdict", "")).lower()
                if verdict not in ("pass", "fail"):
                    continue
                v_ok.labels(vmetric, module).set(int(verdict == "pass"))
                if isinstance(v.get("value_at_review"), (int, float)):
                    v_val.labels(vmetric, module).set(v["value_at_review"])
                v_info.labels(
                    vmetric, module, verdict, str(v.get("reason") or ""), str(v.get("by") or ""), str(v.get("date") or "")
                ).set(1)
            info.labels(
                run["run_id"], (run.get("git_commit") or "unknown")[:7], r.get("bundle_version") or "none", module
            ).set(1)
            if "regressions" in r:
                Gauge("parallax_eval_regressions", "Metrics worse than the baseline", ["module"], registry=reg).labels(
                    module
                ).set(len(r["regressions"] or []))
            Gauge(
                "parallax_eval_scored_timestamp_seconds", "When this suite was last scored", ["module"], registry=reg
            ).labels(module).set(finished)
        send = push_to_gateway if scored else pushadd_to_gateway
        send(gateway, job="parallax_eval", registry=reg, grouping_key={"site": site, "suite": r["suite"]})
    return len(run["results"])


if __name__ == "__main__":
    if len(sys.argv) != 4:
        print(__doc__)
        sys.exit(2)
    print(publish(*sys.argv[1:4]), "suites published")
