"""Every results file reaches the web app with its tables, whichever of the two shapes it uses."""

import json
from pathlib import Path

from parallax.api.app import result_report

ROOT = Path(__file__).resolve().parents[1]
OWN_SCREEN = {"annotation_engine.json"}


def test_a_top_level_table_becomes_the_only_table_and_notes_are_a_list():
    doc = {"title": "Components", "columns": ["Task", "Ours"], "rows": [["C1", 0.95]], "notes": "One run."}
    r = result_report("components.json", doc)
    assert r["tables"] == [{"columns": ["Task", "Ours"], "rows": [["C1", 0.95]]}]
    assert r["notes"] == ["One run."] and r["file"] == "components.json" and "rows" not in r


def test_every_committed_results_file_has_tables_whose_rows_fit_their_columns():
    files = sorted((ROOT / "results").glob("*.json"))
    assert files
    for p in files:
        r = result_report(p.name, json.loads(p.read_text(encoding="utf-8")))
        # The annotation engine report is structured differently and has its own screen (/label/quality).
        assert r["title"] and (r["tables"] or p.name in OWN_SCREEN), p.name
        for t in r["tables"]:
            assert all(len(row) == len(t["columns"]) for row in t["rows"]), p.name
