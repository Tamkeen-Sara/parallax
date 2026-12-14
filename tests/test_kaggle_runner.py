"""``parallax kaggle run`` and ``parallax kaggle dataset``, with the Kaggle CLI replaced by a fake."""

from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path

import pytest

from parallax.pipelines.training import kaggle as kg
from parallax.pipelines.training import kaggle_runner as kr

ROOT = Path(__file__).resolve().parents[1]


class FakeKaggle:
    """Answers the kaggle commands the runner uses and remembers each call."""

    def __init__(self, statuses=("queued", "running", "complete"), push_out="Kernel version 7 successfully pushed.", output_files=None):
        self.calls: list[list[str]] = []
        self.statuses = list(statuses)
        self.push_out = push_out
        self.output_files = output_files if output_files is not None else {"smoke.json": '{"gpu": "Tesla T4"}'}
        self.pushed_folder: Path | None = None
        # Earlier runs attached as kernel sources, with the status each one finished with.
        self.source_status = {"owner/meva-site-a": "KernelWorkerStatus.COMPLETE"}

    def __call__(self, args, timeout):
        a = list(args)[1:]  # drop the kaggle executable
        self.calls.append(a)
        ok = lambda out: subprocess.CompletedProcess(a, 0, out, "")  # noqa: E731
        if a[:2] == ["config", "view"]:
            return ok("- username: someone\n- path: None\n")
        if a[:2] == ["datasets", "status"]:
            return ok("ready")
        if a[:1] == ["datasets"]:
            return ok("Dataset version is being created.")
        if a[:2] == ["kernels", "push"]:
            self.pushed_folder = Path(a[a.index("-p") + 1])
            return ok(self.push_out)
        if a[:2] == ["kernels", "status"] and a[2] in self.source_status:
            return ok(f'{a[2]} has status "{self.source_status[a[2]]}"')
        if a[:2] == ["kernels", "status"]:
            s = self.statuses.pop(0) if len(self.statuses) > 1 else self.statuses[0]
            return ok(f'{a[2]} has status "{s}"')
        if a[:2] == ["kernels", "output"]:
            out = Path(a[a.index("-p") + 1])
            out.mkdir(parents=True, exist_ok=True)
            for name, text in self.output_files.items():
                (out / name).write_text(text)
            return ok("Output file downloaded")
        return subprocess.CompletedProcess(a, 1, "", "unknown command")


def _fake_wheel(out_dir: Path, repo_root: Path) -> Path:
    w = out_dir / "parallax-0.1.0-py3-none-any.whl"
    w.write_bytes(b"wheel")
    return w


def _notebook(tmp_path: Path) -> Path:
    nb = {"nbformat": 4, "nbformat_minor": 5, "metadata": {}, "cells": [{"cell_type": "code", "metadata": {}, "outputs": [], "execution_count": None, "source": ["print('hi')\n"]}]}
    p = tmp_path / "My Smoke_Test.ipynb"
    p.write_text(json.dumps(nb))
    return p


def _run(tmp_path, fake, notebook=None, **kw):
    return kr.run_notebook(notebook or _notebook(tmp_path), cli=kg.KaggleCLI(runner=fake, check_credentials=False),
                           code_builder=_fake_wheel, repo_root=ROOT, sleep=lambda s: None, out=tmp_path / "out",
                           index=tmp_path / "index.jsonl", poll_seconds=0, **kw)


def test_a_run_publishes_code_pushes_waits_and_records_everything(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    fake = FakeKaggle()
    rec = _run(tmp_path, fake, datasets=["owner/meva-site-a"], gpu=True)
    assert rec["status"] == "complete" and rec["kernel"] == "someone/my-smoke-test" and rec["kernel_version"] == 7
    assert rec["code_dataset"] == "someone/parallax-code"
    assert rec["datasets"] == ["owner/meva-site-a", "someone/parallax-code"]
    assert rec["commit"] and len(rec["commit"]) == 40
    assert rec["files"] == [{"path": "smoke.json", "bytes": len('{"gpu": "Tesla T4"}')}]
    assert rec["duration_s"] >= 0
    saved = json.loads((tmp_path / "out" / "run.json").read_text())
    assert saved["status"] == "complete" and saved["kernel_version"] == 7
    assert (tmp_path / "out" / "output" / "smoke.json").exists()
    meta = json.loads((fake.pushed_folder / "kernel-metadata.json").read_text())
    assert meta["enable_gpu"] is True and meta["is_private"] is True and meta["kernel_type"] == "notebook"
    assert meta["dataset_sources"] == ["owner/meva-site-a", "someone/parallax-code"]
    nb = json.loads((fake.pushed_folder / meta["code_file"]).read_text())
    assert "parallax-*.whl" in "".join(nb["cells"][0]["source"]), "the install cell comes first"
    assert "".join(nb["cells"][1]["source"]) == "print('hi')\n"
    line = json.loads((tmp_path / "index.jsonl").read_text().strip())
    assert line["status"] == "complete" and line["kernel"] == "someone/my-smoke-test"
    order = [c[:2] for c in fake.calls]
    assert order.index(["datasets", "status"]) < order.index(["kernels", "push"]) < order.index(["kernels", "output"])


def test_a_script_runs_as_a_script_kernel(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    script = tmp_path / "cache.py"
    script.write_text("print('cache')\n")
    fake = FakeKaggle()
    _run(tmp_path, fake, notebook=script, slug="owner/perception-cache", code_dataset="owner/parallax-code")
    meta = json.loads((fake.pushed_folder / "kernel-metadata.json").read_text())
    assert meta["kernel_type"] == "script" and meta["id"] == "owner/perception-cache" and meta["enable_gpu"] is False
    body = (fake.pushed_folder / "cache.py").read_text()
    assert body.index("parallax-*.whl") < body.index("print('cache')")
    assert ["config", "view"] not in [c[:2] for c in fake.calls], "no account lookup when both slugs are given"


def test_a_failed_run_keeps_its_record_and_log_and_raises(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    fake = FakeKaggle(statuses=("running", "error"), output_files={"my-smoke-test.log": "Traceback: boom"})
    with pytest.raises(kg.KaggleError, match="failed"):
        _run(tmp_path, fake)
    rec = json.loads((tmp_path / "out" / "run.json").read_text())
    assert rec["status"] == "failed" and "error" in rec["error"]
    assert rec["files"] == [{"path": "my-smoke-test.log", "bytes": len("Traceback: boom")}]


def test_the_code_wheel_is_built_from_the_commit_not_the_working_tree(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    git = lambda *a: subprocess.run(["git", "-C", str(repo), *a], check=True, capture_output=True)  # noqa: E731
    git("init", "-q")
    git("config", "user.email", "t@example.org")
    git("config", "user.name", "t")
    (repo / "a.txt").write_text("committed")
    git("add", "a.txt")
    git("commit", "-q", "-m", "one")
    (repo / "a.txt").write_text("edited after the commit")
    (repo / "b.txt").write_text("never committed")
    commit = kr.export_commit(repo, tmp_path / "export")
    assert len(commit) == 40
    assert (tmp_path / "export" / "a.txt").read_text() == "committed"
    assert not (tmp_path / "export" / "b.txt").exists()


def test_kernel_names_are_valid_slugs():
    assert kr.kernel_name("Parallax Smoke_GPU v2") == "parallax-smoke-gpu-v2"
    assert kr.kernel_name("a") == "axx"
    kg.check_slug("owner/" + kr.kernel_name("x" * 80))


# Derived datasets.

def _dataset(tmp_path: Path, manifest: dict | None = None) -> Path:
    d = tmp_path / "derived"
    d.mkdir()
    (d / "cameras.csv").write_text("camera_id\nG328\n")
    if manifest is not None:
        (d / "manifest.json").write_text(json.dumps(manifest))
    return d


def test_dataset_create_is_private_and_writes_metadata(tmp_path):
    fake = FakeKaggle()
    folder = _dataset(tmp_path, {"data_class": "public", "licence": "CC BY 4.0"})
    res = kr.publish_dataset("create", folder, "owner/parallax-meva-site-a", "public", licence="CC-BY-4.0", cli=kg.KaggleCLI(runner=fake, check_credentials=False))
    call = fake.calls[-1]
    assert call[:2] == ["datasets", "create"] and "--public" not in call and res["private"] is True
    meta = json.loads((folder / "dataset-metadata.json").read_text())
    assert meta == {"title": "parallax-meva-site-a", "id": "owner/parallax-meva-site-a", "licenses": [{"name": "CC-BY-4.0"}]}
    kr.publish_dataset("version", folder, "owner/parallax-meva-site-a", "public", message="add GPS", cli=kg.KaggleCLI(runner=fake, check_credentials=False))
    assert fake.calls[-1][:2] == ["datasets", "version"] and fake.calls[-1][-1] == "add GPS"


def test_campus_data_never_goes_to_kaggle(tmp_path, monkeypatch):
    fake = FakeKaggle()
    cli = kg.KaggleCLI(runner=fake, check_credentials=False)
    folder = _dataset(tmp_path, {"site": "seecs", "data_class": "campus"})
    with pytest.raises(kg.KaggleError, match="only public data"):
        kr.publish_dataset("create", folder, "owner/parallax-campus", "campus", cli=cli)
    with pytest.raises(kg.KaggleError, match="declares data_class: campus"):
        kr.publish_dataset("create", folder, "owner/parallax-campus", "public", cli=cli)
    footage = tmp_path / "footage"
    inside = footage / "export"
    inside.mkdir(parents=True)
    monkeypatch.setenv("PARALLAX_FOOTAGE_ROOTS", str(footage))
    with pytest.raises(Exception, match="footage folder"):
        kr.publish_dataset("create", inside, "owner/parallax-export", "public", cli=cli)
    assert fake.calls == [], "nothing was sent"


def test_dataset_metadata_for_another_slug_is_refused(tmp_path):
    folder = _dataset(tmp_path)
    (folder / "dataset-metadata.json").write_text(json.dumps({"id": "owner/other-dataset"}))
    with pytest.raises(kg.KaggleError, match="names owner/other-dataset"):
        kr.publish_dataset("version", folder, "owner/parallax-meva-site-a", "public", cli=kg.KaggleCLI(runner=FakeKaggle(), check_credentials=False))


def test_dataset_cli_needs_the_data_class(tmp_path):
    from typer.testing import CliRunner

    from parallax.cli.main import app

    folder = _dataset(tmp_path)
    res = CliRunner().invoke(app, ["kaggle", "dataset", "create", str(folder), "--slug", "owner/parallax-meva-site-a"])
    # Colour codes, which some terminals add, can fall inside the option's name.
    plain = re.sub(r"\x1b\[[0-9;]*m", "", res.output)
    assert res.exit_code != 0 and "data-class" in plain


def test_large_outputs_stay_on_kaggle_and_earlier_runs_can_be_attached(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    fake = FakeKaggle()
    rec = _run(tmp_path, fake, slug="owner/perception-cache", code_dataset="owner/parallax-code",
               kernel_sources=["owner/meva-site-a"], file_pattern=r"manifest\.json$")
    meta = json.loads((fake.pushed_folder / "kernel-metadata.json").read_text())
    assert meta["kernel_sources"] == ["owner/meva-site-a"]
    out_call = next(c for c in fake.calls if c[:2] == ["kernels", "output"])
    assert out_call[-2] == "--file-pattern" and "manifest" in out_call[-1] and "log" in out_call[-1]
    assert rec["downloaded"] == r"manifest\.json$" and rec["kernel_sources"] == ["owner/meva-site-a"]


def test_the_kernel_title_matches_the_slug_so_kaggle_keeps_the_name(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    fake = FakeKaggle()
    _run(tmp_path, fake, slug="owner/parallax-meva-site-a", code_dataset="owner/parallax-code")
    meta = json.loads((fake.pushed_folder / "kernel-metadata.json").read_text())
    assert meta["id"] == "owner/parallax-meva-site-a" and meta["title"] == "parallax-meva-site-a"


def test_a_run_left_behind_is_followed_to_the_end(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    out = tmp_path / "out"
    out.mkdir()
    (out / "run.json").write_text(json.dumps({"name": "x", "kernel": "owner/wrong-name", "status": "failed", "error": "403",
                                              "pushed_at": 1.0, "started_at": 0.0, "downloaded": "manifest\\.json$", "out_dir": str(out)}))
    fake = FakeKaggle(statuses=("running", "complete"), output_files={"manifest.json": "{}"})
    rec = kr.resume(out, slug="owner/right-name", cli=kg.KaggleCLI(runner=fake, check_credentials=False), sleep=lambda s: None,
                    poll_seconds=0, index=None)
    assert rec["status"] == "complete" and rec["kernel"] == "owner/right-name" and "error" not in rec
    assert json.loads((out / "run.json").read_text())["files"] == [{"path": "manifest.json", "bytes": 2}]
    assert any(c[:3] == ["kernels", "status", "owner/right-name"] for c in fake.calls)


def test_every_attached_dataset_is_ready_before_the_kernel_is_pushed(tmp_path, monkeypatch):
    # A kernel pushed while an attached dataset was still being processed sat queued for hours.
    monkeypatch.chdir(tmp_path)

    class Processing(FakeKaggle):
        def __init__(self):
            super().__init__()
            self.left = {"owner/bundles": 2}

        def __call__(self, args, timeout):
            a = list(args)[1:]
            if a[:2] == ["datasets", "status"] and a[2] in self.left:
                if a[2] == "other/public-data":
                    self.calls.append(a)
                    return subprocess.CompletedProcess(a, 1, "", "403 Client Error: Forbidden")
                if self.left[a[2]]:
                    self.calls.append(a)
                    self.left[a[2]] -= 1
                    return subprocess.CompletedProcess(a, 0, "running", "")
            return super().__call__(args, timeout)

    fake = Processing()
    fake.left["other/public-data"] = 0
    rec = _run(tmp_path, fake, datasets=["owner/bundles", "other/public-data"], gpu=True)
    assert rec["status"] == "complete"
    calls = [tuple(c[:3]) for c in fake.calls]
    push = calls.index(("kernels", "push", "-p"))
    assert [c for c in calls[:push] if c == ("datasets", "status", "owner/bundles")] == [("datasets", "status", "owner/bundles")] * 3
    # Another owner's dataset whose status cannot be read does not stop the run.
    assert ("datasets", "status", "other/public-data") in calls[:push]


def test_an_unfinished_kernel_source_is_refused_before_anything_is_uploaded(tmp_path, monkeypatch):
    # Kaggle silently dropped an errored source at push time and the kernel then sat queued for hours.
    monkeypatch.chdir(tmp_path)
    fake = FakeKaggle()
    fake.source_status["owner/broken-run"] = "KernelWorkerStatus.ERROR"
    with pytest.raises(kg.KaggleError, match="owner/broken-run.*error"):
        _run(tmp_path, fake, slug="owner/replay", code_dataset="owner/parallax-code", kernel_sources=["owner/meva-site-a", "owner/broken-run"])
    assert not any(c[:1] == ["datasets"] or c[:2] == ["kernels", "push"] for c in fake.calls)


def test_a_push_that_drops_a_kernel_source_fails(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    fake = FakeKaggle(push_out="The following are not valid kernel sources and could not be added to the kernel: ['owner/meva-site-a']\n"
                               "Kernel version 1 successfully pushed.")
    with pytest.raises(kg.KaggleError, match="refused a kernel source"):
        _run(tmp_path, fake, slug="owner/replay", code_dataset="owner/parallax-code", kernel_sources=["owner/meva-site-a"])


class Clocked(FakeKaggle):
    """A fake whose kernel stays queued until a push asks for a given GPU, with a clock that advances per poll."""

    def __init__(self, starts_on=None, push_out="Kernel version 1 successfully pushed.", quota="GPU       9.45h  20.55h     30.00h  2026-12-12T00:00:00"):
        super().__init__(statuses=("queued",), push_out=push_out)
        self.starts_on, self.quota, self.now, self.accelerator = starts_on, quota, 0.0, None

    def __call__(self, args, timeout):
        a = list(args)[1:]
        if a[:1] == ["quota"]:
            self.calls.append(a)
            return subprocess.CompletedProcess(a, 0, f"resource  used   remaining  total   refreshAt\n{self.quota}\n", "")
        if a[:2] == ["kernels", "delete"]:
            self.calls.append(a)
            return subprocess.CompletedProcess(a, 0, "deleted successfully", "")
        if a[:2] == ["kernels", "push"]:
            self.accelerator = a[a.index("--accelerator") + 1] if "--accelerator" in a else None
        if a[:2] == ["kernels", "status"] and a[2] not in self.source_status:
            self.calls.append(a)
            self.now += 120
            st = "complete" if self.accelerator == self.starts_on else "queued"
            return subprocess.CompletedProcess(a, 0, f'{a[2]} has status "{st}"', "")
        return super().__call__(args, timeout)


def _gpu_run(tmp_path, fake, **kw):
    return kr.run_notebook(_notebook(tmp_path), cli=kg.KaggleCLI(runner=fake, check_credentials=False), code_builder=_fake_wheel,
                           repo_root=ROOT, sleep=lambda s: None, clock=lambda: fake.now, out=tmp_path / "out", index=None,
                           poll_seconds=0, gpu=True, slug="owner/replay", code_dataset="owner/parallax-code", **kw)


def test_a_gpu_run_names_its_gpu_type(tmp_path, monkeypatch):
    # Kernels pushed without a GPU type sat queued for hours; the same kernel on a T4 started in 30 seconds.
    monkeypatch.chdir(tmp_path)
    fake = Clocked(starts_on="NvidiaTeslaT4")
    rec = _gpu_run(tmp_path, fake)
    push = next(c for c in fake.calls if c[:2] == ["kernels", "push"])
    assert push[-2:] == ["--accelerator", "NvidiaTeslaT4"]
    assert rec["status"] == "complete" and rec["gpu_quota_left_h"] == 20.55 and len(rec["pushes"]) == 1


def test_a_gpu_run_is_refused_when_the_weekly_quota_is_nearly_spent(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    fake = Clocked(quota="GPU       29.60h  0.40h     30.00h  2026-12-12T00:00:00")
    with pytest.raises(kg.KaggleError, match="0.40 h of weekly GPU quota"):
        _gpu_run(tmp_path, fake)
    assert not any(c[:2] == ["kernels", "push"] for c in fake.calls)


def test_a_kernel_stuck_in_the_queue_is_pushed_again_on_the_other_gpu(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    fake = Clocked(starts_on="NvidiaTeslaP100")
    seen = []
    rec = _gpu_run(tmp_path, fake, queue_failover_s=600, on_status=lambda st, t: seen.append(st))
    assert [p["accelerator"] for p in rec["pushes"]] == ["NvidiaTeslaT4", "NvidiaTeslaP100"]
    assert ["kernels", "delete", "owner/replay", "-y"] in fake.calls and rec["status"] == "complete"
    assert any("pushing again on NvidiaTeslaP100" in s for s in seen)


def test_the_failover_stops_after_its_pushes_and_reports_the_queue(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    fake = Clocked(starts_on="nothing")
    with pytest.raises(kg.KaggleError, match="still queued"):
        _gpu_run(tmp_path, fake, queue_failover_s=600, max_pushes=3)
    assert sum(c[:2] == ["kernels", "push"] for c in fake.calls) == 3


def test_a_kernel_with_earlier_versions_is_never_deleted(tmp_path, monkeypatch):
    # Deleting it would lose the output of its earlier versions, which other runs may attach.
    monkeypatch.chdir(tmp_path)
    fake = Clocked(starts_on="nothing", push_out="Kernel version 4 successfully pushed.")
    with pytest.raises(kg.KaggleError, match="still queued"):
        _gpu_run(tmp_path, fake, queue_failover_s=600)
    assert not any(c[:2] == ["kernels", "delete"] for c in fake.calls)
