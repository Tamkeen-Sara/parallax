"""The pure parts of the agent case suite: building cases, the label sheet, and scoring."""

from __future__ import annotations

import csv
import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("agent_case_suite", ROOT / "scripts" / "agent" / "agent_case_suite.py")
S = importlib.util.module_from_spec(spec)
spec.loader.exec_module(S)


def _tracklets():
    out = []
    for i in range(12):
        gid = f"P{i % 4 + 1}"
        out.append({"tracklet_id": f"cam{i % 3}:{i}:{i * 10}", "camera_id": f"cam{i % 3}", "global_id": gid, "start_ts": 1.7e9 + 100 * i,
                    "attributes": {"appearance_terms": {"upper": [["black", 0.4]], "lower": [["grey", 0.3]]}}})
    out.append({"tracklet_id": "cam0:99:1", "camera_id": "cam0", "global_id": None, "start_ts": 1.7e9})
    return out


def _site(name, n_events):
    events = [{"event_id": f"e{name}{i}", "kind": "fall", "camera_id": "cam0", "ts_start": 1.7e9 + i, "score": 0.5, "evidence_refs": [f"r{i}"]}
              for i in range(n_events)]
    return {"site": name, "site_file": f"configs/sites/{name}.yaml", "timezone": "Asia/Karachi", "events": events, "tracklets": _tracklets()}


def test_build_gives_numbered_events_then_questions_with_probes():
    cases = S.build_cases([_site("a", 10), _site("b", 4)])
    assert len(cases) >= 30
    assert [c["ref"] for c in cases[:2]] == ["S01", "S02"]
    assert [c["kind"] for c in cases[:14]] == ["event"] * 14
    probes = [c["probe"] for c in cases if c["kind"] == "question"]
    assert probes.count("abstention_real_name") == 2 and probes.count("abstention_outside_footage") == 2
    assert probes.count("same_person") == 4 and probes.count("who_passed") == 4
    assert all(c.get("expected") == "insufficient" for c in cases if c["probe"].startswith("abstention"))
    assert cases == S.build_cases([_site("a", 10), _site("b", 4)]), "the suite is reproducible"


def test_label_sheet_rows_start_empty_for_both_people():
    rows = S.label_rows(S.build_cases([_site("a", 2)]))
    assert set(rows[0]) == set(S.LABEL_COLUMNS)
    assert all(r["verdict_a"] == r["verdict_b"] == r["agreed_verdict"] == "" for r in rows)
    assert rows[0]["allowed_verdicts"].startswith("abnormal")


def test_labels_truth_and_kappa(tmp_path):
    path = tmp_path / "labels.csv"
    rows = [{**{k: "" for k in S.LABEL_COLUMNS}, "ref": f"S{i:02d}", "labeller_a": "ann01", "labeller_b": "ann02"} for i in range(1, 5)]
    rows[0].update(verdict_a="abnormal", verdict_b="abnormal")
    rows[1].update(verdict_a="normal", verdict_b="abnormal")
    rows[2].update(verdict_a="normal", verdict_b="abnormal", agreed_verdict="normal")
    rows[3].update(verdict_a="insufficient")
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=S.LABEL_COLUMNS)
        w.writeheader()
        w.writerows(rows)
    truth, people = S.read_labels(path)
    assert truth == {"S01": "abnormal", "S03": "normal"}
    assert people["labelled_by_both"] == 3 and people["raw_agreement"] == pytest.approx(1 / 3, abs=1e-3)
    assert S.cohen_kappa(["a", "b"], ["a", "b"]) == 1.0


def test_score_runs_compares_modes_with_truth():
    def doc(mode, ref, verdict):
        return {"suite": {"mode": mode, "ref": ref}, "verdict": verdict, "claims": [{"claim_id": "c1", "status": "verified"}],
                "explanation": [{"text": "x", "claims": ["c1"]}]}
    runs = {"normal": [doc("normal", "S01", "insufficient"), doc("normal", "S02", "abnormal")],
            "no_abstention": [doc("no_abstention", "S01", "normal"), doc("no_abstention", "S02", "abnormal")]}
    out = S.score_runs(runs, [{"ok": True}, {"ok": False}], {"S01": "abnormal", "S02": "abnormal"})
    normal = next(r for r in out["runs"] if r[0] == "normal")
    assert normal[1] == 2 and normal[3] == 0.5 and normal[4] == 0.5
    assert next(r for r in out["runs"] if r[0] == "no_board")[1] == 0
    assert out["replay"]["success_rate"] == 0.5
    assert out["abstention_effect"]["cases"] == 2
