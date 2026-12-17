"""Publish one evaluation report to the Pushgateway, one group per site and suite.

The real work (which metrics exist, pass marks, reviewer verdicts) lives in
``parallax.pipelines.evaluation.pushgateway``, the same module ``parallax eval run --pushgateway``
calls automatically after a run. This script exists only for a report that was not pushed at the
time it ran: a saved ``runs/eval/<run_id>/report.json``, or the summary kept in git at
``results/eval_<site>.json`` (which has no regression list, so ``parallax_eval_regressions`` is
not published from it).

Usage: python scripts/eval_publish.py <report file> <site> <gateway>
Example: python scripts/eval_publish.py results/eval_meva_a.json meva_a localhost:9091
"""
import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

from parallax.pipelines.evaluation.pushgateway import load_verdicts, parse_mark, push_run

SUITES_DIR = Path("configs/suites")


def load_suites(folder: Path = SUITES_DIR) -> dict:
    """Suite name -> {'module': ..., 'pass_marks': {...}} from the suite YAML files.

    Used by the verdict review page to show a suite's module and benchmark beside a saved report,
    which does not always carry them itself (a results/eval_<site>.json summary does not).
    """
    import yaml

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


def from_results_file(doc: dict) -> dict:
    """Turn a results/eval_<site>.json summary into the shape ``push_run`` expects."""
    run_id = doc["run_id"]
    started = datetime.strptime(run_id[:16], "%Y%m%dT%H%M%SZ").replace(tzinfo=timezone.utc)
    match = re.search(r"commit (\w+)", doc.get("source") or "")
    suites: dict[str, dict] = {}
    for table in doc["tables"]:
        col = {name: i for i, name in enumerate(table["columns"])}
        for row in table["rows"]:
            name = row[col["Suite"]]
            s = suites.setdefault(
                name, {"suite": name, "metrics": {}, "checks": {}, "pass_marks": {}, "bundle_version": None}
            )
            metric, value, result = row[col["Metric"]], row[col["Value"]], row[col["Result"]]
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                s["metrics"][metric] = value
            if result in ("pass", "fail"):
                mark = row[col["Pass mark"]] if "Pass mark" in col else None
                s["checks"][metric] = {"ok": result == "pass", "mark": mark, "value": value}
                if mark:
                    s["pass_marks"][metric] = mark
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


def publish(report_path: str, site: str, gateway: str) -> int:
    run = load(report_path)
    push_run(run, site, f"http://{gateway}" if "://" not in gateway else gateway)
    return len(run["results"])


if __name__ == "__main__":
    if len(sys.argv) != 4:
        print(__doc__)
        sys.exit(2)
    print(publish(*sys.argv[1:4]), "suites published")
