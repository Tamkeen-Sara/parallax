"""Every results table names the run behind it, and a table that could not be produced keeps its old run (A1)."""

import json
import subprocess
from pathlib import Path

import pytest
import yaml

from parallax.pipelines.evaluation.tables import SECTION, load_catalogue, refresh_tables

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture()
def results(tmp_path):
    folder = tmp_path / "results"
    folder.mkdir()
    for name in ("made.json", "kaggle.json", "other_site.json"):
        (folder / name).write_text(json.dumps({"title": name, "tables": []}))
    (folder / "README.md").write_text("# Results\n\nintro\n\n## Evaluation runs per site\n\nkept\n")
    cat = tmp_path / "results.yaml"
    cat.write_text(yaml.safe_dump({
        "made.json": {"sites": ["a"], "command": ["make.py", "--out", "{out}"]},
        "kaggle.json": {"sites": ["any"], "run_id": "kaggle owner/kernel", "commit": "abc1234"},
        "other_site.json": {"sites": ["b"], "command": ["make.py", "--out", "{out}"]},
    }))
    return folder, cat


def producer(title, code=0):
    def run(args):
        if code == 0:
            Path(args[-1]).write_text(json.dumps({"title": title, "tables": []}))
        return subprocess.CompletedProcess(args, code, "", "Traceback\nOperationalError: no database")
    return run


def test_produced_tables_carry_the_evaluation_run_and_recorded_ones_keep_their_own(results):
    folder, cat = results
    out = {o["file"]: o for o in refresh_tables("a", "run-1", "c0mm1t", folder, cat, producer("new"))}
    assert out["made.json"]["status"] == "written" and out["made.json"]["detail"] == "numbers changed"
    assert "other_site.json" not in out
    made, kaggle = (json.loads((folder / n).read_text()) for n in ("made.json", "kaggle.json"))
    assert (made["title"], made["run_id"], made["code_commit"]) == ("new", "run-1", "c0mm1t")
    assert (kaggle["run_id"], kaggle["code_commit"]) == ("kaggle owner/kernel", "abc1234")

    again = {o["file"]: o for o in refresh_tables("a", "run-2", "c0mm1t", folder, cat, producer("new"))}
    assert again["made.json"]["detail"] == "same numbers"
    readme = (folder / "README.md").read_text()
    assert readme.count(SECTION) == 1 and "kept" in readme and "intro" in readme
    assert "run-2" in readme and "run-1" not in readme and "kaggle owner/kernel" in readme


def test_a_failed_command_keeps_the_stored_table_under_its_old_run(results):
    folder, cat = results
    refresh_tables("a", "run-1", "c0mm1t", folder, cat, producer("good"))
    out = {o["file"]: o for o in refresh_tables("a", "run-2", "c0mm1t", folder, cat, producer("bad", code=1))}
    assert out["made.json"]["status"] == "kept" and "no database" in out["made.json"]["detail"]
    doc = json.loads((folder / "made.json").read_text())
    assert (doc["title"], doc["run_id"]) == ("good", "run-1")


def test_a_missing_input_is_named_and_the_command_is_not_run(results):
    folder, cat = results
    doc = yaml.safe_load(cat.read_text())
    doc["made.json"]["needs"] = [str(folder / "absent.jsonl")]
    cat.write_text(yaml.safe_dump(doc))
    out = {o["file"]: o for o in refresh_tables("a", "run-1", "c", folder, cat, lambda args: pytest.fail("the command ran"))}
    assert out["made.json"]["status"] == "kept" and "absent.jsonl" in out["made.json"]["detail"]


def test_every_committed_results_table_is_in_the_catalogue_with_a_run():
    entries = load_catalogue(ROOT / "configs" / "results.yaml")
    tracked = subprocess.run(["git", "ls-files", "results/*.json"], cwd=ROOT, capture_output=True, text=True).stdout.split()
    # The eval_<site>.json files are written by the evaluation run itself and carry its id already.
    names = {Path(t).name for t in tracked if not Path(t).name.startswith("eval_")}
    assert names <= set(entries), f"add to configs/results.yaml: {sorted(names - set(entries))}"
    for name, e in entries.items():
        assert e["sites"] and (e.get("command") or e.get("stamped_by") or (e.get("run_id") and e.get("commit"))), name
