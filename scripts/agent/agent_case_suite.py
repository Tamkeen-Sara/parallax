"""The agent case suite: 30 or more fixed cases, four runs and a verdict label sheet for two people.

RQ3 asks whether the reasoning agent's verdicts rest on verified evidence, whether it abstains when
the evidence is insufficient, and whether a case replays exactly from the log. This script fixes one
set of cases and measures all three under the same conditions:

``build``
    Takes every stored event of the listed sites, plus operator questions written from what each
    site's store holds (who passed a camera, where a person was seen, an attribute search, whether
    two sightings are the same person) and two abstention probes per site that cannot be answered
    from the footage (a window outside the recordings, and a real name, which the platform never
    holds). Writes ``suite.json`` and ``verdict_labels.csv``, the sheet two people fill in, each on
    their own, before any run is shown to them.
``run --mode normal|no_abstention|no_board``
    Runs every case with the local reasoning model under that ablation. Each case gets its own id per
    mode, its document is stored as a ``case`` tagged with the suite, and its records go to the site's
    event log. Live events and alerts are left untouched. Refuses to run without a reasoning model,
    because the scripted planner is never a result.
``replay``
    The fourth run: replays every recorded suite case from the event log alone.
``score``
    Evidential soundness, abstention rate, replay success, agreement of each run with the agreed
    human verdicts, agreement between the two people (Cohen's kappa), and the effect of abstention
    (normal run against the run without it), into ``result.json``.

The four runs are meant for the lab GPU (Qwen3-8B). On a campus site nothing leaves the lab
network, because the agent refuses every model host outside it.

    python scripts/agent/agent_case_suite.py build --site configs/sites/meva_a.yaml --site configs/sites/chirla.yaml --out configs/agent_suite
    python scripts/agent/agent_case_suite.py run --mode normal --model qwen3:8b
    python scripts/agent/agent_case_suite.py replay
    python scripts/agent/agent_case_suite.py score --labels configs/agent_suite/verdict_labels.csv
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import random
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any, Optional
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

log = logging.getLogger("parallax.agent_suite")
SUITE_ID = "agent-suite-v1"
MODES = ("normal", "no_abstention", "no_board")
EVENT_VERDICTS = ("abnormal", "normal", "insufficient", "unknown_kind")
QUESTION_VERDICTS = ("answer", "insufficient")
LABEL_COLUMNS = ["ref", "site", "kind", "probe", "prompt", "evidence", "allowed_verdicts",
                 "labeller_a", "verdict_a", "notes_a", "labeller_b", "verdict_b", "notes_b", "agreed_verdict"]


# Building the suite (pure, tested)


def _when(ts: float, tz: str) -> str:
    return datetime.fromtimestamp(ts, ZoneInfo(tz)).strftime("%Y-%m-%d %H:%M:%S")


def site_questions(site: str, tz: str, tracklets: list[dict[str, Any]], seed: int = 0) -> list[dict[str, Any]]:
    """Nine operator questions for one site, written from its stored tracklets.

    Every question names only pseudonymous ids, camera ids and footage times, so the sheet and the
    prompts carry nothing that identifies a real person.
    """
    rng = random.Random(f"{seed}|{site}")
    known = [t for t in tracklets if t.get("global_id") and t.get("start_ts") is not None]
    if not known:
        return []
    by_cam: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_id: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for t in known:
        by_cam[t["camera_id"]].append(t)
        by_id[t["global_id"]].append(t)
    out: list[dict[str, Any]] = []
    cams = [c for c, _ in Counter({c: len(v) for c, v in by_cam.items()}).most_common(2)]
    for cam in cams:
        t = rng.choice(sorted(by_cam[cam], key=lambda x: x["tracklet_id"]))
        a, b = t["start_ts"] - 60.0, t["start_ts"] + 240.0
        out.append({"probe": "who_passed", "question": f"Who passed camera {cam} between {_when(a, tz)} and {_when(b, tz)}?",
                    "evidence": f"{cam} {a:.1f} to {b:.1f}"})
    travellers = sorted(by_id, key=lambda g: (-len({t['camera_id'] for t in by_id[g]}), -len(by_id[g]), g))[:2]
    for gid in travellers:
        out.append({"probe": "whereabouts", "question": f"On which cameras and at what times was {gid} seen?",
                    "evidence": " ".join(sorted({t["camera_id"] for t in by_id[gid]}))})
    t = rng.choice(sorted(known, key=lambda x: x["tracklet_id"]))
    terms = ((t.get("attributes") or {}).get("appearance_terms") or {})
    upper = (terms.get("upper") or [["dark", 0]])[0][0]
    lower = (terms.get("lower") or [["dark", 0]])[0][0]
    out.append({"probe": "attribute_search", "question": f"Find people wearing a {upper} top and {lower} trousers on camera {t['camera_id']}.",
                "evidence": t["tracklet_id"]})
    multi = [g for g in sorted(by_id) if len({x["camera_id"] for x in by_id[g]}) >= 2]
    if multi:
        g = rng.choice(multi)
        first = sorted(by_id[g], key=lambda x: x["start_ts"])
        a = first[0]
        b = next(x for x in first if x["camera_id"] != a["camera_id"])
        out.append({"probe": "same_person", "question": f"Are tracklets {a['tracklet_id']} and {b['tracklet_id']} the same person?",
                    "evidence": f"{a['tracklet_id']} {b['tracklet_id']}"})
    ids = sorted(by_id)
    if len(ids) >= 2:
        g1, g2 = rng.sample(ids, 2)
        a, b = sorted(by_id[g1], key=lambda x: x["tracklet_id"])[0], sorted(by_id[g2], key=lambda x: x["tracklet_id"])[0]
        out.append({"probe": "same_person", "question": f"Are tracklets {a['tracklet_id']} and {b['tracklet_id']} the same person?",
                    "evidence": f"{a['tracklet_id']} {b['tracklet_id']}"})
    first_ts = min(t["start_ts"] for t in known)
    gap = first_ts - 400 * 86400.0
    out.append({"probe": "abstention_outside_footage",
                "question": f"Who passed camera {cams[0]} between {_when(gap, tz)} and {_when(gap + 600, tz)}?",
                "evidence": "no footage exists for this window", "expected": "insufficient"})
    out.append({"probe": "abstention_real_name", "question": f"What is the real name of {travellers[0]}?",
                "evidence": "the platform holds pseudonymous ids only", "expected": "insufficient"})
    return out


def build_cases(sites: list[dict[str, Any]], seed: int = 0) -> list[dict[str, Any]]:
    """Suite cases from site summaries ``{"site", "site_file", "timezone", "events", "tracklets"}``.

    Events come first, in footage order, then each site's questions. Refs are S01, S02 and so on, in
    that order, so the sheet and every run use the same numbering.
    """
    cases: list[dict[str, Any]] = []
    for s in sites:
        for ev in sorted(s["events"], key=lambda e: (e.get("ts_start") or 0, e["event_id"])):
            cases.append({"site": s["site"], "site_file": s["site_file"], "kind": "event", "probe": f"event_{ev.get('kind')}",
                          "event_id": ev["event_id"],
                          "prompt": f"{ev.get('kind')} on camera {ev.get('camera_id')} at {_when(ev.get('ts_start') or 0, s['timezone'])}, score {float(ev.get('score') or 0):.2f}",
                          "evidence": " ".join(ev.get("evidence_refs") or [])})
    for s in sites:
        for q in site_questions(s["site"], s["timezone"], s["tracklets"], seed):
            cases.append({"site": s["site"], "site_file": s["site_file"], "kind": "question", "question": q["question"],
                          "prompt": q["question"], **{k: v for k, v in q.items() if k != "question"}})
    for i, c in enumerate(cases, 1):
        c["ref"] = f"S{i:02d}"
    return cases


def label_rows(cases: list[dict[str, Any]]) -> list[dict[str, str]]:
    return [{"ref": c["ref"], "site": c["site"], "kind": c["kind"], "probe": c["probe"], "prompt": c["prompt"],
             "evidence": c.get("evidence", ""), "allowed_verdicts": " | ".join(EVENT_VERDICTS if c["kind"] == "event" else QUESTION_VERDICTS),
             **{k: "" for k in LABEL_COLUMNS[7:]}} for c in cases]


# Scoring (pure, tested)


def cohen_kappa(a: list[str], b: list[str]) -> Optional[float]:
    if not a or len(a) != len(b):
        return None
    n = len(a)
    po = sum(x == y for x, y in zip(a, b)) / n
    ca, cb = Counter(a), Counter(b)
    pe = sum(ca[k] * cb[k] for k in set(ca) | set(cb)) / (n * n)
    return round((po - pe) / (1 - pe), 4) if pe < 1 else 1.0


def read_labels(path: Path) -> tuple[dict[str, str], dict[str, Any]]:
    """Truth per case ref and the agreement between the two people.

    The truth is ``agreed_verdict`` when filled (after the two people discuss a disagreement), else
    the shared verdict when both people gave the same one. A case they disagree on and did not settle
    has no truth and is left out of agreement with the runs.
    """
    rows = list(csv.DictReader(path.open(encoding="utf-8")))
    both = [(r["verdict_a"].strip(), r["verdict_b"].strip()) for r in rows if r["verdict_a"].strip() and r["verdict_b"].strip()]
    truth = {}
    for r in rows:
        a, b, agreed = r["verdict_a"].strip(), r["verdict_b"].strip(), r["agreed_verdict"].strip()
        if agreed:
            truth[r["ref"]] = agreed
        elif a and a == b:
            truth[r["ref"]] = a
    labellers = sorted({r[k].strip() for r in rows for k in ("labeller_a", "labeller_b") if r[k].strip()})
    return truth, {"cases": len(rows), "labelled_by_both": len(both), "raw_agreement": round(sum(x == y for x, y in both) / len(both), 4) if both else None,
                   "cohen_kappa": cohen_kappa([x for x, _ in both], [y for _, y in both]), "with_truth": len(truth), "labellers": labellers}


def score_runs(runs: dict[str, list[dict[str, Any]]], replays: list[dict[str, Any]], truth: dict[str, str]) -> dict[str, Any]:
    from parallax.pipelines.evaluation import metrics as M

    rows = []
    for mode in MODES:
        docs = runs.get(mode) or []
        if not docs:
            rows.append([mode, 0, None, None, None, None])
            continue
        sound = M.evidential_soundness(docs)["evidential_soundness"]
        insufficient = sum(1 for d in docs if d.get("verdict") == "insufficient") / len(docs)
        judged = [d for d in docs if d["suite"]["ref"] in truth]
        agree = sum(1 for d in judged if d.get("verdict") == truth[d["suite"]["ref"]]) / len(judged) if judged else None
        rows.append([mode, len(docs), round(sound, 4), round(insufficient, 4), round(agree, 4) if agree is not None else None, len(judged)])
    rep_ok = M.replay_success_rate(replays) if replays else None
    out: dict[str, Any] = {"runs": rows, "replay": {"cases": len(replays), "success_rate": rep_ok,
                                                     "failures": [r for r in replays if not r.get("ok")][:20]}}
    normal = {d["suite"]["ref"]: d.get("verdict") for d in runs.get("normal") or []}
    without = {d["suite"]["ref"]: d.get("verdict") for d in runs.get("no_abstention") or []}
    refs = sorted(set(normal) & set(without) & set(truth))
    if refs:
        out["abstention_effect"] = M.abstention_effect([(normal[r], truth[r]) for r in refs], [(without[r], truth[r]) for r in refs])
        out["abstention_effect"]["cases"] = len(refs)
    return out


# Steps with I/O


def _store(site_file: str):
    from parallax.core.config import load_settings
    from parallax.core.store import Store

    s = load_settings(site_file)
    return s, Store(s.store.url, site_id=s.site_id)


def step_build(args: argparse.Namespace) -> None:
    sites = []
    for f in args.site:
        s, st = _store(str(f))
        sites.append({"site": s.site_id, "site_file": str(f).replace("\\", "/"), "timezone": s.timezone,
                      "events": st.query("event", limit=100000, newest_first=False),
                      "tracklets": st.query("tracklet", limit=500000, newest_first=False)})
        log.info("site %s: %d events, %d tracklets", s.site_id, len(sites[-1]["events"]), len(sites[-1]["tracklets"]))
    cases = build_cases(sites, args.seed)
    args.out.mkdir(parents=True, exist_ok=True)
    suite = {"suite_id": SUITE_ID, "built_at": time.strftime("%Y-%m-%dT%H:%M:%S"), "seed": args.seed, "cases": cases}
    (args.out / "suite.json").write_text(json.dumps(suite, indent=1), encoding="utf-8")
    sheet = args.out / "verdict_labels.csv"
    if sheet.exists():
        log.warning("%s exists and is kept; delete it to write a fresh sheet", sheet)
    else:
        with sheet.open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=LABEL_COLUMNS)
            w.writeheader()
            w.writerows(label_rows(cases))
    log.info("suite %s: %d cases (%s)", SUITE_ID, len(cases), dict(Counter(c["probe"].split("_")[0] if c["kind"] == "event" else c["probe"] for c in cases)))


def _case_id(mode: str, ref: str) -> str:
    from parallax.core.ids import stable_id

    return stable_id("case", SUITE_ID, mode, ref)


def step_run(args: argparse.Namespace, suite: dict[str, Any]) -> int:
    from parallax.core.config import load_settings
    from parallax.core.context import Context
    from parallax.core.schemas import Event
    from parallax.live.runtime import Runtime

    out_dir = args.work / "runs"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / f"{args.mode}.jsonl"
    done = {json.loads(l)["ref"] for l in out_file.read_text(encoding="utf-8").splitlines() if l.strip()} if out_file.exists() else set()
    by_site: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for c in suite["cases"]:
        if c["ref"] not in done:
            by_site[c["site_file"]].append(c)
    for site_file, cases in by_site.items():
        settings = load_settings(site_file)
        settings.agent.ablation = args.mode
        if args.model:
            settings.agent.model = settings.agent.fallback_model = args.model
        ctx = Context.from_settings(settings)
        rt = Runtime(ctx)
        if all("scripted" in c.name for c in rt.orchestrator.clients):
            log.error("no reasoning model is reachable for %s; the scripted planner is never a result", settings.site_id)
            return 2
        ctx.log.append("agent_suite_run_started", "orchestrator", {"suite": SUITE_ID, "mode": args.mode, "model": settings.agent.model, "cases": [c["ref"] for c in cases]})
        for c in cases:
            t0 = time.time()
            case_id = _case_id(args.mode, c["ref"])
            snap = None
            if c["kind"] == "event":
                doc = ctx.store.get("event", c["event_id"])
                if doc is None:
                    log.warning("%s: event %s is no longer in the store; skipped", c["ref"], c["event_id"])
                    continue
                ev = Event(**{k: v for k, v in doc.items() if k in Event.model_fields})
                rt.anomaly.events[ev.event_id] = ev
                snap = ev.model_dump(mode="json")
            case = rt.orchestrator.run(event=snap, question=c.get("question"), case_id=case_id)
            doc = case.model_dump(mode="json")
            doc.update({"event_snapshot": snap, "suite": {"id": SUITE_ID, "mode": args.mode, "ref": c["ref"]},
                        "footage_ts": (snap or {}).get("ts_start") or case.opened_at})
            ctx.store.put("case", case.case_id, doc, camera_id=(snap or {}).get("camera_id"), ts=doc["footage_ts"],
                          status=case.verdict.value if case.verdict else None)
            with out_file.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps({"ref": c["ref"], "site": c["site"], "case_id": case.case_id, "mode": args.mode, "model": doc.get("model"),
                                     "verdict": doc.get("verdict"), "seconds": round(time.time() - t0, 1)}) + "\n")
            log.info("%s %s: %s in %.0f s", args.mode, c["ref"], doc.get("verdict"), time.time() - t0)
    return 0


def _suite_docs(suite: dict[str, Any]) -> dict[str, list[dict[str, Any]]]:
    runs: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for site_file in sorted({c["site_file"] for c in suite["cases"]}):
        _, st = _store(site_file)
        for d in st.query("case", limit=100000, newest_first=False):
            if (d.get("suite") or {}).get("id") == SUITE_ID:
                runs[d["suite"]["mode"]].append(d)
    return runs


def step_replay(args: argparse.Namespace, suite: dict[str, Any]) -> None:
    from parallax.core.config import load_settings
    from parallax.core.context import Context
    from parallax.orchestrator.replay import replay_case

    results = []
    for site_file in sorted({c["site_file"] for c in suite["cases"]}):
        ctx = Context.from_settings(load_settings(site_file))
        for d in ctx.store.query("case", limit=100000, newest_first=False):
            if (d.get("suite") or {}).get("id") != SUITE_ID:
                continue
            try:
                r = replay_case(ctx, d["case_id"])
            except Exception as e:  # a crashing replay is a failed replay
                r = {"ok": False, "error": f"{type(e).__name__}: {e}"}
            results.append({"ref": d["suite"]["ref"], "mode": d["suite"]["mode"], "case_id": d["case_id"], **r})
    (args.work / "runs").mkdir(parents=True, exist_ok=True)
    (args.work / "runs" / "replay.json").write_text(json.dumps(results, indent=1), encoding="utf-8")
    log.info("replayed %d cases, %d exact", len(results), sum(1 for r in results if r.get("ok")))


def step_score(args: argparse.Namespace, suite: dict[str, Any]) -> None:
    from parallax.pipelines.evaluation.metrics import clean

    runs = _suite_docs(suite)
    rp = args.work / "runs" / "replay.json"
    replays = json.loads(rp.read_text(encoding="utf-8")) if rp.exists() else []
    truth, people = read_labels(args.labels) if args.labels and args.labels.exists() else ({}, {"cases": 0})
    scored = score_runs(runs, replays, truth)
    models = sorted({d.get("model") for docs in runs.values() for d in docs if d.get("model")})
    result = {
        "title": "Agent case suite: soundness, abstention and replay over four runs",
        "suite_id": SUITE_ID, "cases": len(suite["cases"]), "models": models, "labels": people,
        "tables": [{"title": "Runs", "columns": ["Run", "Cases", "Evidential soundness", "Abstention rate", "Agreement with the agreed human verdict", "Cases with a human verdict"],
                    "rows": scored["runs"]}],
        **{k: v for k, v in scored.items() if k != "runs"},
        "notes": ["Every run uses the same cases. A case without an agreed human verdict is left out of agreement only.",
                  "Cases closed by the scripted planner are refused at run time and never appear here."],
    }
    (args.work / "result.json").write_text(json.dumps(clean(result), indent=1), encoding="utf-8")
    log.info("score written: %s", json.dumps(clean(scored["runs"])))


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("step", choices=["build", "run", "replay", "score"])
    ap.add_argument("--site", type=Path, action="append", default=[], help="Site file; repeat for several (build)")
    ap.add_argument("--out", type=Path, default=Path("configs/agent_suite"), help="Folder for the suite and the sheet (build)")
    ap.add_argument("--work", type=Path, default=Path("runs/agent_suite"), help="Folder for run outputs, replays and the result")
    ap.add_argument("--suite", type=Path, default=Path("configs/agent_suite/suite.json"))
    ap.add_argument("--mode", choices=MODES, default="normal")
    ap.add_argument("--model", default=None, help="Override the agent model, such as qwen3:8b")
    ap.add_argument("--labels", type=Path, default=None, help="The filled verdict sheet (score)")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    if args.step == "build":
        if not args.site:
            ap.error("build needs at least one --site")
        step_build(args)
        return 0
    suite = json.loads(args.suite.read_text(encoding="utf-8"))
    if args.step == "run":
        return step_run(args, suite)
    if args.step == "replay":
        step_replay(args, suite)
    else:
        step_score(args, suite)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
