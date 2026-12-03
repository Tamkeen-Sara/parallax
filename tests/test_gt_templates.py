"""Task T9: the sheet templates have exactly the columns of the build spec, ready to import into Google Sheets."""

from __future__ import annotations

from pathlib import Path

import pytest

TEMPLATES = Path(__file__).resolve().parents[1] / "docs" / "gt" / "templates"
SPEC = {
    "tracker": "item_id type assignee status start_time end_time minutes guideline_version link notes",
    "session_log": "session_id local_id time_hhmmss direction seat annotator",
    "session_checks": "session_id time_hhmmss phones_visible heads_down people_visible annotator",
    "session_person_checks": "session_id time_hhmmss local_id activity annotator",
    "scene_quarters": "session_id quarter room_state lighting quality description annotator",
    "ledger": "global_id issued_by date first_session",
    "mapping": "session_id local_id global_id status linked_by date assisted helper_model perceived_gender role role_evidence evidence_note mapping_version",
    "aliases": "old_global_id kept_global_id reason date",
    "possible_queue": "session_a local_a session_b local_b candidate_global_id reason sections resolved",
    "anchor_checks": "date camera_pair anchor_description time_cam_a time_cam_b walk_seconds offset_estimate window_accepted note",
}


@pytest.mark.parametrize("name", sorted(SPEC))
def test_template_header(name):
    lines = (TEMPLATES / f"{name}.csv").read_text(encoding="utf-8").strip().splitlines()
    assert lines == [",".join(SPEC[name].split())]


def test_no_extra_templates():
    assert {p.stem for p in TEMPLATES.glob("*.csv")} == set(SPEC)
