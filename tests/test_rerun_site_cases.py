"""Running a site's cases again keeps the old case and takes it out of the score only when it was replaced."""

import importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location("rerun", Path(__file__).resolve().parents[1] / "scripts/rerun_site_cases.py")
rerun = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rerun)


class FakeStore:
    def __init__(self):
        self.docs = {}

    def put(self, kind, key, doc, **_):
        self.docs[(kind, key)] = doc


def test_same_case_id_keeps_a_copy_and_lets_the_new_run_replace_the_case():
    store = FakeStore()
    old = {"case_id": "case-a", "verdict": "abnormal", "model": "qwen3:1.7b"}
    rerun.supersede(store, old, "case-a", "log broke")
    kinds = [k for k, _ in store.docs]
    assert kinds == ["case_superseded"]
    kept = next(iter(store.docs.values()))
    assert kept["verdict"] == "abnormal" and kept["superseded_reason"] == "log broke"


def test_new_case_id_marks_the_old_case_superseded():
    store = FakeStore()
    old = {"case_id": "case-old", "verdict": "insufficient", "model": "scripted-offline-planner"}
    rerun.supersede(store, old, "case-new", "log broke")
    assert store.docs[("case", "case-old")]["superseded_by"] == "case-new"


def test_restore_puts_the_old_case_back_unchanged():
    store = FakeStore()
    store.docs[("case", "case-a")] = {"case_id": "case-a", "verdict": "insufficient", "model": rerun.SCRIPTED}
    old = {"case_id": "case-a", "verdict": "abnormal", "model": "qwen3:1.7b", "event_snapshot": {"camera_id": "G341"}}
    rerun.restore(store, old)
    assert store.docs[("case", "case-a")] == old
