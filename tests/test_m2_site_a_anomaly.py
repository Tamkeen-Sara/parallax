"""The M2 site A summary of scripts/m2_site_a_anomaly.py on a hand made event log."""

import importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location("m2", Path(__file__).resolve().parents[1] / "scripts" / "m2_site_a_anomaly.py")
m2 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m2)


def rec(log_kind, **payload):
    return {"kind": log_kind, "payload": payload}


def test_cascade_counts_separates_stages_and_alert_kinds():
    log = [
        rec("event_flagged", event_id="e1", camera_id="A", kind="abandoned_object", score=0.6),
        rec("event_flagged", event_id="e2", camera_id="B", kind="abandoned_object", score=0.6),
        rec("tier2", event_id="e1", status="escalated", tier2={}),
        rec("tier2", event_id="e2", status="escalated", tier2={}),
        rec("alert_raised", kind="anomaly", camera_id="A", rule_id="default-anomaly"),
        rec("alert_raised", kind="health", camera_id="B", rule_id="default-frozen"),
    ]
    cases = [{"event_id": "e1", "verdict": "abnormal"}, {"event_id": "e2", "verdict": "insufficient"}]
    c = m2.cascade_counts(log, cases)
    assert c["flags_by_kind"] == {"abandoned_object": 2}
    assert c["tier2_status"] == {"escalated": 2}
    assert c["agent_verdicts"] == {"abnormal": 1, "insufficient": 1}
    assert c["alerts_by_kind"] == {"anomaly": 1, "health": 1}
    assert c["anomaly_alert_cameras"] == {"A": 1}


def test_flag_matches_only_object_activities_on_its_camera_in_the_window():
    flags = [{"event_id": "e1", "camera_id": "A", "kind": "abandoned_object"}]
    spans = {"e1": (100.0, 110.0)}
    truth = [
        {"camera_id": "A", "activity": "person_puts_down_object", "ts_start": 75.0, "ts_end": 80.0},
        {"camera_id": "A", "activity": "person_picks_up_object", "ts_start": 150.0, "ts_end": 155.0},
        {"camera_id": "B", "activity": "person_transfers_object", "ts_start": 100.0, "ts_end": 101.0},
        {"camera_id": "A", "activity": "person_talks_to_person", "ts_start": 100.0, "ts_end": 105.0},
    ]
    out = m2.match_flags(flags, spans, truth, window_s=30.0)
    assert out[0]["labelled_nearby"] == ["person_puts_down_object"]
    assert m2.match_flags(flags, spans, truth, window_s=10.0)[0]["labelled_nearby"] == []


def test_public_rows_take_c7_and_c8_only():
    comp = {"columns": ["Task", "Component", "Benchmark", "Metric", "Paper", "Ours", "Note"],
            "rows": [["C7", "vad", "Avenue", "Micro AUC", 0.9, 0.8, ""], ["C9", "attr", "PA", "mA", 0.8, 0.79, ""], ["C8", "fall", "Le2i", "F1", 0.96, 0.79, ""]]}
    assert [r[0] for r in m2.public_rows(comp)] == ["C7", "C8"]
