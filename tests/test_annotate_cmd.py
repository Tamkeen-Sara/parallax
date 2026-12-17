"""Edge cases of the ``parallax annotate`` CLI itself (parallax/cli/annotate_cmd.py): every error
path a bad task name, a bad flag combination, or a failed lower-level call takes, each ending in
the right exit code and a message on stderr, not a stack trace. The lower-level functions these
commands call (records building, the engine, studies, releases, accounts) have their own tests
elsewhere; this file is only about the CLI wrapper's own branches."""

from __future__ import annotations

from pathlib import Path

import yaml
from typer.testing import CliRunner

from parallax.cli import annotate_cmd
from parallax.cli.annotate_cmd import annotate_app

ROOT = Path(__file__).resolve().parents[1]
runner = CliRunner()


def _site(tmp_path: Path) -> Path:
    site = tmp_path / "site.yaml"
    site.write_text(yaml.safe_dump({"site": "t", "data_class": "public", "store": {
        "url": f"sqlite:///{(tmp_path / 'db.sqlite').as_posix()}", "evidence_dir": str(tmp_path / "ev"),
        "eventlog_path": str(tmp_path / "log.jsonl"), "artifacts_dir": str(tmp_path / "art")}}))
    return site


def test_tasks_lists_every_spec_and_fails_on_a_bad_one(tmp_path, monkeypatch):
    good = yaml.safe_load((ROOT / "configs/annotation/tasks/identity_pair.yaml").read_text())
    (tmp_path / "identity_pair.yaml").write_text(yaml.safe_dump(good))
    (tmp_path / "broken.yaml").write_text("name: broken\n")  # missing required fields
    monkeypatch.setattr(annotate_cmd, "TASKS", tmp_path)

    res = runner.invoke(annotate_app, ["tasks"])
    assert res.exit_code == 1
    assert "ok   identity_pair" in res.output
    assert "FAIL broken.yaml" in res.output


def test_a_task_spec_that_does_not_exist_exits_2_with_a_plain_message(tmp_path):
    site = _site(tmp_path)
    res = runner.invoke(annotate_app, ["run", "--task", "no_such_task", "--records", str(tmp_path / "records.jsonl"), "--site", str(site)])
    assert res.exit_code == 2
    assert "no task spec" in res.output and "no_such_task" in res.output


def test_records_refuses_with_neither_release_nor_from_store(tmp_path):
    site = _site(tmp_path)
    res = runner.invoke(annotate_app, ["records", "--out", str(tmp_path / "out"), "--site", str(site)])
    assert res.exit_code == 2
    assert "--release or --from-store" in res.output


def test_run_reports_a_backend_error_building_a_model_step_with_no_answers(tmp_path, monkeypatch):
    """A spec whose proposer is a model step (``recorded``) needs ``--answers``; with none, the CLI
    must report it as a plain message and exit 2, not run a single record through a backend that
    was never built."""
    spec = yaml.safe_load((ROOT / "configs/annotation/tasks/identity_pair.yaml").read_text())
    spec["proposer"] = {"backend": "recorded"}
    spec.pop("judge", None)
    (tmp_path / "identity_pair.yaml").write_text(yaml.safe_dump(spec))
    monkeypatch.setattr(annotate_cmd, "TASKS", tmp_path)
    site = _site(tmp_path)

    res = runner.invoke(annotate_app, ["run", "--task", "identity_pair", "--records", str(tmp_path / "missing_records.jsonl"), "--site", str(site)])
    assert res.exit_code == 2
    assert "pass --answers" in res.output
    assert not (tmp_path / "missing_records.jsonl").exists(), "the backend failed before any record file was read or written"


def test_release_refuses_a_task_with_nothing_decided(tmp_path):
    site = _site(tmp_path)
    res = runner.invoke(annotate_app, ["release", "--tasks", "identity_pair", "--out", str(tmp_path / "rel"), "--site", str(site)])
    assert res.exit_code == 2
    assert "no decided items to release" in res.output
    assert not (tmp_path / "rel").exists()


def test_add_user_reports_a_weak_password_and_creates_no_account(tmp_path, monkeypatch):
    site = _site(tmp_path)
    monkeypatch.setenv("PARALLAX_TEST_PASSWORD", "short")
    res = runner.invoke(annotate_app, ["add-user", "--pseudonym", "ann09", "--password-env", "PARALLAX_TEST_PASSWORD", "--site", str(site)])
    assert res.exit_code == 2
    assert "at least 10 characters" in res.output

    from parallax.core.context import Context
    ctx = Context.load(str(site))
    assert ctx.store.get("user", "ann09") is None


def test_study_refuses_an_unknown_queue(tmp_path):
    site = _site(tmp_path)
    res = runner.invoke(annotate_app, ["study", "--queue", "no-such-queue", "--annotators", "ann01,ann02", "--site", str(site)])
    assert res.exit_code == 2
    assert "unknown queue" in res.output
