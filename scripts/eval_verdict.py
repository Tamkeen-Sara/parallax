"""Set, list or clear reviewer verdicts for evaluation metrics.

A verdict is a person's pass or fail for one metric of one suite on one site, after comparing the
value with its benchmark. It is kept in configs/eval_verdicts.yaml, which is in git, so it stays
for every later run and every team member sees it. A verdict needs a reason. It also records who
set it, the date, and the value it was based on, so the dashboard can show when a later run
changed that value.

Usage:
  python scripts/eval_verdict.py list [site]
  python scripts/eval_verdict.py set <site> <suite> <metric> pass|fail --reason "..." --by <name>
  python scripts/eval_verdict.py clear <site> <suite> <metric>

After a change, publish again so Grafana shows it:
  python scripts/eval_publish.py results/eval_<site>.json <site> localhost:9091
"""
import argparse
import json
import sys
from datetime import date
from pathlib import Path

import yaml

VERDICTS_FILE = Path("configs/eval_verdicts.yaml")
HEADER = """\
# Reviewer verdicts for evaluation metrics. Set them on the verdict page (http://localhost:9092)
# or with scripts/eval_verdict.py, not by hand.
# A verdict replaces the automatic pass or fail on the Model quality dashboard and stays for every
# later run until a person changes it. Each one records the value it was based on, a reason, who set
# it and when. The automatic result is still published, in the collapsed record row.
"""


def read() -> list:
    if not VERDICTS_FILE.exists():
        return []
    doc = yaml.safe_load(VERDICTS_FILE.read_text(encoding="utf-8")) or {}
    return list(doc.get("verdicts") or [])


def write(items: list) -> None:
    items = sorted(items, key=lambda v: (v["site"], v["suite"], v["metric"]))
    body = yaml.safe_dump({"verdicts": items}, sort_keys=False, allow_unicode=True, width=100)
    VERDICTS_FILE.parent.mkdir(parents=True, exist_ok=True)
    VERDICTS_FILE.write_text(HEADER + body, encoding="utf-8")


def current_value(site: str, suite: str, metric: str):
    """The metric's value in results/eval_<site>.json, if that file has it."""
    p = Path("results") / f"eval_{site}.json"
    if not p.exists():
        return None
    doc = json.loads(p.read_text(encoding="utf-8"))
    for table in doc.get("tables") or []:
        col = {name: i for i, name in enumerate(table["columns"])}
        for row in table["rows"]:
            if row[col["Suite"]] == suite and row[col["Metric"]] == metric:
                v = row[col["Value"]]
                return v if isinstance(v, (int, float)) and not isinstance(v, bool) else None
    return None


def main() -> int:
    ap = argparse.ArgumentParser(description="Reviewer verdicts for evaluation metrics.")
    sub = ap.add_subparsers(dest="cmd", required=True)
    ls = sub.add_parser("list")
    ls.add_argument("site", nargs="?")
    st = sub.add_parser("set")
    st.add_argument("site")
    st.add_argument("suite")
    st.add_argument("metric")
    st.add_argument("verdict", choices=["pass", "fail"])
    st.add_argument("--reason", required=True, help="Why, after comparing the value with the benchmark")
    st.add_argument("--by", required=True, help="Your name or account")
    st.add_argument("--value", type=float, help="Value judged; default: the value in results/eval_<site>.json")
    cl = sub.add_parser("clear")
    cl.add_argument("site")
    cl.add_argument("suite")
    cl.add_argument("metric")
    a = ap.parse_args()

    items = read()
    if a.cmd == "list":
        shown = [v for v in items if not a.site or v["site"] == a.site]
        for v in shown:
            print(f'{v["site"]:10} {v["suite"]:28} {v["metric"]:24} {v["verdict"]:5} '
                  f'value {v.get("value_at_review")}  by {v.get("by")} on {v.get("date")}: {v.get("reason")}')
        print(len(shown), "verdicts")
        return 0

    key = (a.site, a.suite, a.metric)
    rest = [v for v in items if (v["site"], v["suite"], v["metric"]) != key]
    if a.cmd == "clear":
        if len(rest) == len(items):
            print("No verdict for", *key)
            return 1
        write(rest)
        print("Cleared", *key)
        return 0

    if not a.reason.strip():
        print("A reason is required.")
        return 2
    value = a.value if a.value is not None else current_value(a.site, a.suite, a.metric)
    if value is None:
        print(f"Warning: no value for {a.suite} / {a.metric} in results/eval_{a.site}.json. "
              "Check the names, or give --value.")
    rest.append({
        "site": a.site, "suite": a.suite, "metric": a.metric, "verdict": a.verdict,
        "value_at_review": value, "reason": a.reason.strip(), "by": a.by, "date": date.today().isoformat(),
    })
    write(rest)
    print(f"Saved: {a.site} {a.suite} {a.metric} = {a.verdict} (value {value})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
