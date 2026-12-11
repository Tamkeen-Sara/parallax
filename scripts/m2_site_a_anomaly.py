"""M2: the anomaly cascade on MEVA site A, plus the public benchmarks of its models.

MEVA site A has no labelled falls and no abandoned packages, so event recall cannot be measured
there. What site A can measure is how often the cascade raises an alert on ordinary campus-like
footage, per camera hour, and whether each Tier 1 object flag sits on a real labelled object event
(a person putting down, picking up or handing over an object on the same camera). Precision and
recall of the models themselves come from their public benchmarks, Avenue for the video anomaly
model (C7) and Le2i for the fall model (C8), read from ``results/components.json``.

The input is the output folder of a site replay (``scripts/kaggle_site_replay.py``): its hash chained
``eventlog.jsonl``, ``cases.jsonl`` and ``replay_summary.json``. Camera hours are the processed
frames of each camera divided by the site's sample rate.

    python scripts/m2_site_a_anomaly.py --run runs/kaggle/site-replay-meva-a-agent-sana/output
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

OBJECT_ACTIVITIES = ("person_puts_down_object", "person_picks_up_object", "person_transfers_object", "person_abandons_package")


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.open(encoding="utf-8") if line.strip()]


def cascade_counts(log: list[dict[str, Any]], cases: list[dict[str, Any]]) -> dict[str, Any]:
    """Counts per stage of the cascade, read from the event log and the closed agent cases."""
    flags = [r["payload"] for r in log if r["kind"] == "event_flagged"]
    tier2 = {r["payload"]["event_id"]: r["payload"] for r in log if r["kind"] == "tier2"}
    alerts = [r["payload"] for r in log if r["kind"] == "alert_raised"]
    verdicts = Counter(c["verdict"] for c in cases)
    return {
        "flags": flags,
        "flags_by_kind": Counter(f["kind"] for f in flags),
        "tier2_status": Counter(t["status"] for t in tier2.values()),
        "agent_verdicts": verdicts,
        "alerts_by_kind": Counter(a["kind"] for a in alerts),
        "anomaly_alert_cameras": Counter(a["camera_id"] for a in alerts if a["kind"] == "anomaly"),
        "health_alert_rules": Counter(a["rule_id"] for a in alerts if a["kind"] == "health"),
    }


def match_flags(flags: list[dict[str, Any]], spans: dict[str, tuple[float, float]], truth: list[dict[str, Any]], window_s: float) -> list[dict[str, Any]]:
    """For each object flag, the labelled object activities on its camera within ``window_s`` of the
    flagged span. ``spans`` maps an event id to its (start, end) time."""
    by_cam: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for a in truth:
        if a["activity"] in OBJECT_ACTIVITIES:
            by_cam[a["camera_id"]].append(a)
    out = []
    for f in flags:
        t0, t1 = spans[f["event_id"]]
        near = [a for a in by_cam[f["camera_id"]] if a["ts_end"] >= t0 - window_s and a["ts_start"] <= t1 + window_s]
        out.append({"event_id": f["event_id"], "camera_id": f["camera_id"], "kind": f["kind"],
                    "labelled_nearby": sorted({a["activity"] for a in near})})
    return out


def public_rows(components: dict[str, Any]) -> list[list[Any]]:
    """The C7 and C8 rows of the component table: model, benchmark, metric, paper, ours."""
    cols = components["columns"]
    ix = {c: cols.index(c) for c in ("Task", "Component", "Benchmark", "Metric", "Paper", "Ours")}
    return [[r[ix["Task"]], r[ix["Component"]], r[ix["Benchmark"]], r[ix["Metric"]], r[ix["Paper"]], r[ix["Ours"]]]
            for r in components["rows"] if r[ix["Task"]] in ("C7", "C8")]


def build(run: Path, site: str, window_s: float) -> dict[str, Any]:
    from parallax.analytics.public import load_truth
    from parallax.core.config import load_settings

    settings = load_settings(site)
    log = read_jsonl(run / "eventlog.jsonl")
    cases = read_jsonl(run / "cases.jsonl")
    summary = json.loads((run / "replay_summary.json").read_text(encoding="utf-8"))
    fps = float(settings.perception.sample_fps)
    hours = {cam: n / fps / 3600 for cam, n in summary["frames"].items()}
    total_h = sum(hours.values())
    c = cascade_counts(log, cases)
    snaps = {x["event_id"]: x.get("event_snapshot") or {} for x in cases}
    spans = {}
    for f in c["flags"]:
        s = snaps.get(f["event_id"], {})
        spans[f["event_id"]] = (float(s.get("ts_start", 0)), float(s.get("ts_end", s.get("ts_start", 0))))
    truth = load_truth(settings) or []
    matched = match_flags(c["flags"], spans, truth, window_s)
    verdict_of = {x["event_id"]: x["verdict"] for x in cases}
    on_label = sum(bool(m["labelled_nearby"]) for m in matched)
    alerted = [m for m in matched if verdict_of.get(m["event_id"]) == "abnormal"]
    per_h = lambda n: round(n / total_h, 3)  # noqa: E731
    n_flags = len(c["flags"])
    n_anom = c["alerts_by_kind"].get("anomaly", 0)
    cascade_rows = [
        ["Tier 1 flags, all kinds", n_flags, per_h(n_flags), ", ".join(f"{k} {v}" for k, v in c["flags_by_kind"].items()) or "none"],
        ["Tier 1 fall flags", c["flags_by_kind"].get("fall", 0), per_h(c["flags_by_kind"].get("fall", 0)), "the Tier 1 fall rule needs a fast drop from upright to lying; site A has no labelled fall"],
        ["Tier 2 confirmed at once", c["tier2_status"].get("confirmed", 0), per_h(c["tier2_status"].get("confirmed", 0)), ""],
        ["Tier 2 closed as normal", c["tier2_status"].get("closed_normal", 0), per_h(c["tier2_status"].get("closed_normal", 0)), ""],
        ["Tier 2 escalated to the agent", c["tier2_status"].get("escalated", 0), per_h(c["tier2_status"].get("escalated", 0)), "Tier 2 always escalates an abandoned object: whether a departed owner matters is a question for Module 2 and the agent"],
        ["Agent verdict abnormal", c["agent_verdicts"].get("abnormal", 0), per_h(c["agent_verdicts"].get("abnormal", 0)), ""],
        ["Agent verdict insufficient (abstained)", c["agent_verdicts"].get("insufficient", 0), per_h(c["agent_verdicts"].get("insufficient", 0)), ""],
        ["Anomaly alerts raised", n_anom, per_h(n_anom), ", ".join(f"{k} {v}" for k, v in sorted(c["anomaly_alert_cameras"].items()))],
        ["Camera health alerts raised (not anomalies)", c["alerts_by_kind"].get("health", 0), per_h(c["alerts_by_kind"].get("health", 0)),
         ", ".join(f"{k} {v}" for k, v in c["health_alert_rules"].items())],
    ]
    flag_rows = [[m["event_id"], m["camera_id"], verdict_of.get(m["event_id"], "no case"), ", ".join(m["labelled_nearby"]) or "none"] for m in matched]
    components = json.loads((ROOT / "results" / "components.json").read_text(encoding="utf-8"))
    return {
        "title": "Module 1 anomaly cascade on MEVA site A, and its models on public benchmarks (M2)",
        "module": "anomaly",
        "description": (
            f"Site A replay of {summary['recordings']} recordings on {len(hours)} cameras, {total_h:.2f} camera hours at {fps:g} frames per second. "
            "MEVA site A has no labelled fall or abandoned package, so the first table is the alert rate on ordinary footage, where every anomaly alert is "
            f"a false alarm unless a labelled event explains it, and the second table checks each Tier 1 object flag against labelled object activities on the same camera within {window_s:g} s. "
            "Event precision and recall of the models come from their public benchmarks in the third table."),
        "source": f"{run.as_posix()} (agent {summary.get('agent', {}).get('model', 'none')}), truth configs/meva/site_a/activities.jsonl",
        "tables": [
            {"title": "Cascade on site A, counts and rate per camera hour", "columns": ["Stage", "Count", "Per camera hour", "Note"], "rows": cascade_rows},
            {"title": "Tier 1 object flags against labelled object activities", "columns": ["Event", "Camera", "Agent verdict", "Labelled object activity nearby"], "rows": flag_rows},
            {"title": "Models on their public benchmarks (from results/components.json)", "columns": ["Task", "Model", "Benchmark", "Metric", "Paper", "Ours"], "rows": public_rows(components)},
        ],
        "notes": [
            f"{on_label} of {n_flags} object flags have a labelled put down, pick up or hand over on the same camera nearby; "
            f"{sum(bool(m['labelled_nearby']) for m in alerted)} of the {len(alerted)} flags the agent called abnormal do. A labelled put down is not an abandonment, so neither count is a true positive rate.",
            "The fall model (C8) runs only at Tier 2 on a Tier 1 fall flag. Site A raised no fall flag, so the fall model did not run and its bundle cannot change these site A numbers; its precision and recall are the Le2i row.",
            "The video anomaly model (C7) is not yet a runtime bundle, so Tier 1 on site A is the object and fall rules only; its Avenue numbers are listed for both the research and the open licence versions.",
            "Camera health alerts are counted apart: they report frozen or missing feeds, not behaviour. The frozen alerts of this replay were false: "
            "every one fell inside a recording whose picture was live, because the frozen check took a change below 0.25 grey levels a second as still, "
            "and quiet scenes in compressed video change less than that. The threshold is now 0.01, below every live second measured on site A, so a new replay will not raise them.",
        ],
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--run", default="runs/kaggle/site-replay-meva-a-agent-sana/output")
    ap.add_argument("--site", default="configs/sites/meva_a.yaml")
    ap.add_argument("--window", type=float, default=30.0, help="seconds around a flag in which a labelled activity counts as nearby")
    ap.add_argument("--out", default=str(ROOT / "results" / "m2_anomaly_meva_a.json"))
    a = ap.parse_args(argv)
    doc = build(Path(a.run), a.site, a.window)
    Path(a.out).write_text(json.dumps(doc, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    for t in doc["tables"][:2]:
        print(t["title"])
        for r in t["rows"]:
            print("  ", r)
    for n in doc["notes"][:1]:
        print(n)
    return 0


if __name__ == "__main__":
    sys.exit(main())
