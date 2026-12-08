"""Kaggle backend with the subprocess layer mocked: no kaggle CLI or network needed."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from parallax.core.bundle import Registry, export_bundle
from parallax.core.eventlog import EventLog
from parallax.pipelines.training import kaggle as kg
from parallax.pipelines.training.config import load_config, load_config_text
from parallax.pipelines.training.notebook import CONFIG_TAG

REPO = Path(__file__).resolve().parents[1]
CLIP_CFG = REPO / "configs/training/reid_clip.yaml"
SLUG = "tamkeensara/parallax-reid-train"


def _small_bundle(tmp: Path) -> Path:
    tmp.mkdir(parents=True, exist_ok=True)
    w = tmp / "w.npy"
    np.save(w, np.ones(4, np.float32))
    return export_bundle(
        tmp / "bundle", module="anomaly", component="fall", name="t", files={"weights.npy": w}, framework="numpy",
        io={"features": "pose-window-v3", "window_seconds": 2.0}, calibration={"threshold": 0.5, "persistence_windows": 2},
    )


class FakeKaggle:
    """Stands in for the kaggle executable. Records every call and scripts the replies."""

    def __init__(self, statuses=("queued", "running", "complete"), bundle_zip: Path | None = None, status_format='{slug} has status "{s}"', push_out="Kernel version 1 successfully pushed."):
        self.calls: list[list[str]] = []
        self.statuses = list(statuses)
        self.bundle_zip = bundle_zip
        self.status_format = status_format
        self.push_out = push_out
        self.pushed_folder: Path | None = None
        self.dataset_exists = False
        self.code_folder: Path | None = None

    def __call__(self, args, timeout):
        args = list(args)
        self.calls.append(args)
        sub = args[1:3]
        if sub == ["datasets", "status"]:
            if not self.dataset_exists:
                # What Kaggle really answers for a dataset that does not exist yet.
                return subprocess.CompletedProcess(args, 1, "", "403 Client Error: Forbidden for url: https://api.kaggle.com/v1/datasets.DatasetApiService/GetDatasetStatus")
            return subprocess.CompletedProcess(args, 0, "ready", "")
        if sub in (["datasets", "create"], ["datasets", "version"]):
            self.dataset_exists = True
            self.code_folder = Path(args[args.index("-p") + 1])
            return subprocess.CompletedProcess(args, 0, "Dataset version is being created.", "")
        if sub == ["kernels", "push"]:
            self.pushed_folder = Path(args[args.index("-p") + 1])
            return subprocess.CompletedProcess(args, 0, self.push_out, "")
        if sub == ["kernels", "status"]:
            s = self.statuses.pop(0) if len(self.statuses) > 1 else self.statuses[0]
            return subprocess.CompletedProcess(args, 0, self.status_format.format(slug=args[3], s=s), "")
        if sub == ["kernels", "output"]:
            out = Path(args[args.index("-p") + 1])
            out.mkdir(parents=True, exist_ok=True)
            (out / "parallax-reid-train.log").write_text("log")
            (out / "summary.json").write_text("{}")
            if self.bundle_zip:
                shutil.copy(self.bundle_zip, out / "bundle.zip")
            return subprocess.CompletedProcess(args, 0, "Output file downloaded", "")
        return subprocess.CompletedProcess(args, 1, "", "unknown command")


def _cli(fake) -> kg.KaggleCLI:
    return kg.KaggleCLI(runner=fake, check_credentials=False)


def test_push_writes_valid_metadata_and_notebook(tmp_path):
    fake = FakeKaggle()
    res = kg.push(CLIP_CFG, SLUG, work_dir=tmp_path / "push", cli=_cli(fake))
    assert fake.calls[0][:3] == ["kaggle", "kernels", "push"]
    meta = json.loads((tmp_path / "push" / "kernel-metadata.json").read_text())
    assert meta["id"] == SLUG and meta["title"] == "parallax-reid-train"
    assert meta["code_file"] == "parallax_reid_train.ipynb" and meta["kernel_type"] == "notebook"
    assert meta["enable_gpu"] is True and meta["enable_internet"] is True and meta["is_private"] is True
    ks = load_config(CLIP_CFG).kaggle
    assert meta["dataset_sources"] == ks.dataset_sources + [ks.code_dataset]
    nb = json.loads((tmp_path / "push" / meta["code_file"]).read_text())
    assert nb["nbformat"] == 4
    cfg_cell = next(c for c in nb["cells"] if CONFIG_TAG in c["metadata"].get("tags", []))
    ns: dict = {}
    exec("".join(cfg_cell["source"]), ns)
    assert load_config_text(ns["CONFIG_YAML"]).config_hash == load_config(CLIP_CFG).config_hash == res["config_hash"]
    assert ns["REPO_URL"] == "https://github.com/Tamkeen-Sara/parallax"


def test_push_arguments_override_config(tmp_path):
    fake = FakeKaggle()
    res = kg.push(CLIP_CFG, SLUG, ["me/other-data"], ["some-comp"], enable_gpu=False, enable_internet=False, work_dir=tmp_path / "p", cli=_cli(fake), overrides={"epochs": 2})
    meta = res["metadata"]
    # The code dataset is always attached, since the notebook installs the code from it.
    assert meta["dataset_sources"] == ["me/other-data", "tamkeensara/parallax-code"] and meta["competition_sources"] == ["some-comp"]
    assert meta["enable_gpu"] is False and meta["enable_internet"] is False
    assert res["config_hash"] == load_config(CLIP_CFG, {"epochs": 2}).config_hash


def test_push_reports_error_text_even_with_exit_zero(tmp_path):
    fake = FakeKaggle(push_out="Kernel push error: Notebook not found")
    with pytest.raises(kg.KaggleError, match="could not find|push reported"):
        kg.push(CLIP_CFG, SLUG, work_dir=tmp_path / "p", cli=_cli(fake))


def test_invalid_slug_is_rejected(tmp_path):
    with pytest.raises(kg.KaggleError, match="invalid kernel slug"):
        kg.push(CLIP_CFG, "no-owner", work_dir=tmp_path, dry_run=True)


@pytest.mark.parametrize("fmt", ['{slug} has status "{s}"', '{slug} has status "KernelWorkerStatus.{s}"'])
def test_wait_until_complete(fmt):
    statuses = ["queued", "running", "running", "complete"]
    if "KernelWorkerStatus" in fmt:
        statuses = [s.upper() for s in statuses]
    fake = FakeKaggle(statuses=statuses, status_format=fmt)
    sleeps: list[float] = []
    seen: list[str] = []
    st = kg.wait(SLUG, poll_seconds=5, cli=_cli(fake), sleep=sleeps.append, on_status=lambda s, e: seen.append(s))
    assert st == "complete"
    assert sleeps == [5, 5, 5]
    assert seen == ["queued", "running", "complete"]


def test_wait_survives_a_network_blip_but_not_a_wrong_slug():
    calls = {"n": 0}

    def flaky(args, timeout):
        calls["n"] += 1
        if calls["n"] == 2:
            return subprocess.CompletedProcess(args, 1, "", "socket.gaierror: getaddrinfo failed")
        s = "running" if calls["n"] < 4 else "complete"
        return subprocess.CompletedProcess(args, 0, f'{SLUG} has status "{s}"', "")

    assert kg.wait(SLUG, poll_seconds=0, cli=_cli(flaky), sleep=lambda s: None) == "complete"

    def missing(args, timeout):
        return subprocess.CompletedProcess(args, 1, "", "404 Client Error: Not Found")

    with pytest.raises(kg.KaggleError):
        kg.wait(SLUG, poll_seconds=0, cli=_cli(missing), sleep=lambda s: None)


def test_wait_raises_on_error_and_timeout():
    with pytest.raises(kg.KaggleError, match="status 'error'"):
        kg.wait(SLUG, cli=_cli(FakeKaggle(statuses=["running", "error"])), sleep=lambda s: None)
    t = iter(range(0, 10_000, 100))
    with pytest.raises(kg.KaggleError, match="giving up"):
        kg.wait(SLUG, poll_seconds=1, timeout=250, cli=_cli(FakeKaggle(statuses=["running"])), sleep=lambda s: None, clock=lambda: next(t))


def test_parse_status_variants():
    assert kg.parse_status('a/b has status "complete"') == "complete"
    assert kg.parse_status('a/b has status "KernelWorkerStatus.CANCEL_ACKNOWLEDGED"') == "cancelacknowledged"
    assert kg.parse_status("running") == "running"


def test_download_find_bundle_and_pull_into_registry(tmp_path):
    bundle = _small_bundle(tmp_path / "src")
    fake = FakeKaggle(bundle_zip=bundle)
    reg = Registry(tmp_path / "artifacts")
    log = EventLog(tmp_path / "log.jsonl")
    res = kg.pull(SLUG, tmp_path / "out", reg, log, cli=_cli(fake))
    assert Path(res["bundle"]).name == "bundle.zip"
    assert res["imported"]["key"] == "anomaly/fall"
    assert log.records(kind="bundle_imported")[0]["payload"]["slug"] == SLUG
    assert log.verify()["ok"]


def test_find_bundle_fallbacks_and_failure(tmp_path):
    bundle = _small_bundle(tmp_path / "src")
    d = tmp_path / "dl"
    d.mkdir()
    shutil.copy(bundle, d / "something_else.zip")
    assert kg.find_bundle(d).name == "something_else.zip"
    empty = tmp_path / "empty"
    empty.mkdir()
    (empty / "k.log").write_text("Traceback")
    with pytest.raises(kg.KaggleError, match="k.log"):
        kg.find_bundle(empty)


def test_run_remote_full_round_trip(tmp_path):
    bundle = _small_bundle(tmp_path / "src")
    fake = FakeKaggle(bundle_zip=bundle)
    reg = Registry(tmp_path / "artifacts")
    log = EventLog(tmp_path / "log.jsonl")
    out = kg.run_remote(CLIP_CFG, SLUG, registry=reg, log=log, out_dir=tmp_path / "k", poll_seconds=0, cli=_cli(fake), sleep=lambda s: None, code_builder=_fake_wheel)
    assert out["status"] == "complete" and out["imported"]["key"] == "anomaly/fall"
    kinds = [r["kind"] for r in log.records()]
    assert kinds == ["kaggle_code_published", "kaggle_push", "bundle_imported"]
    assert [c[1:3] for c in fake.calls] == [
        ["datasets", "status"], ["datasets", "create"], ["datasets", "status"],
        ["kernels", "push"], ["kernels", "status"], ["kernels", "status"], ["kernels", "status"], ["kernels", "output"],
    ]
    meta = json.loads((fake.pushed_folder / "kernel-metadata.json").read_text())
    assert "tamkeensara/parallax-code" in meta["dataset_sources"]
    assert out["code"]["created"] is True


def _fake_wheel(out_dir: Path, repo_root: Path) -> Path:
    w = out_dir / "parallax-0.1.0-py3-none-any.whl"
    w.write_bytes(b"wheel")
    return w


def test_code_publish_creates_then_versions_a_private_dataset(tmp_path):
    fake = FakeKaggle()
    first = kg.publish_code("tamkeensara/parallax-code", _cli(fake), repo_root=REPO, work_dir=tmp_path / "c1", builder=_fake_wheel, sleep=lambda s: None)
    second = kg.publish_code("tamkeensara/parallax-code", _cli(fake), repo_root=REPO, work_dir=tmp_path / "c2", builder=_fake_wheel, sleep=lambda s: None)
    assert first["created"] is True and second["created"] is False
    assert ["datasets", "version"] == fake.calls[-2][1:3]
    meta = json.loads((tmp_path / "c2" / "dataset-metadata.json").read_text())
    assert meta["id"] == "tamkeensara/parallax-code"
    build = json.loads((tmp_path / "c2" / "BUILD.json").read_text())
    assert build["wheel"] == "parallax-0.1.0-py3-none-any.whl" and "uncommitted_changes" in build
    with pytest.raises(kg.KaggleError, match="invalid code dataset slug"):
        kg.publish_code("Bad Slug", _cli(fake), builder=_fake_wheel)


def test_run_remote_downloads_log_on_failure(tmp_path):
    fake = FakeKaggle(statuses=["running", "error"])
    with pytest.raises(kg.KaggleError):
        kg.run_remote(CLIP_CFG, SLUG, out_dir=tmp_path / "k", cli=_cli(fake), sleep=lambda s: None, sync_code=False)
    assert (tmp_path / "k" / "output" / "parallax-reid-train.log").exists()


def test_missing_cli_and_credentials_give_actionable_errors(tmp_path, monkeypatch):
    monkeypatch.setattr(kg.shutil, "which", lambda name: None)
    # The CLI is missing only when neither the console script nor the Python module is installed.
    monkeypatch.setattr(kg.importlib.util, "find_spec", lambda name: None)
    with pytest.raises(kg.KaggleError, match="pip install kaggle"):
        kg.status(SLUG)
    monkeypatch.setattr(kg.shutil, "which", lambda name: "/usr/bin/kaggle")
    for var in ("KAGGLE_USERNAME", "KAGGLE_KEY", "KAGGLE_API_TOKEN", "KAGGLE_CONFIG_DIR"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setattr(kg.Path, "home", classmethod(lambda cls: tmp_path))
    with pytest.raises(kg.KaggleError, match="kaggle.json"):
        kg.status(SLUG)


def test_nonzero_exit_includes_hint():
    def runner(args, timeout):
        return subprocess.CompletedProcess(args, 1, "", "401 - Unauthorized")

    with pytest.raises(kg.KaggleError, match="credentials"):
        kg.status(SLUG, kg.KaggleCLI(runner=runner, check_credentials=False))


def test_code_publish_pauses_before_trusting_ready(tmp_path):
    # Right after an upload Kaggle still reports the previous version as ready, so the first
    # status check after the upload comes only after the settle pause.
    fake = FakeKaggle()
    fake.dataset_exists = True
    sleeps: list[float] = []
    kg.publish_code("tamkeensara/parallax-code", _cli(fake), repo_root=REPO, work_dir=tmp_path / "c", builder=_fake_wheel,
                    sleep=sleeps.append, settle_seconds=90)
    assert sleeps == [90]
    assert [c[1:3] for c in fake.calls] == [["datasets", "status"], ["datasets", "version"], ["datasets", "status"]]


def test_wait_reports_a_kernel_stuck_in_the_queue():
    t = iter(range(0, 100_000, 600))
    with pytest.raises(kg.KaggleError, match="still queued after 60 minutes"):
        kg.wait(SLUG, poll_seconds=1, cli=_cli(FakeKaggle(statuses=["queued"])), sleep=lambda s: None, clock=lambda: next(t))
    # A queue that clears in time, and no limit at all, both still reach the end.
    t = iter(range(0, 100_000, 600))
    fake = FakeKaggle(statuses=["queued", "queued", "running", "complete"])
    assert kg.wait(SLUG, poll_seconds=1, cli=_cli(fake), sleep=lambda s: None, clock=lambda: next(t)) == "complete"
    t = iter(range(0, 100_000, 600))
    fake = FakeKaggle(statuses=["queued"] * 9 + ["complete"])
    assert kg.wait(SLUG, poll_seconds=1, cli=_cli(fake), sleep=lambda s: None, clock=lambda: next(t), queued_limit=None) == "complete"


def test_every_gpu_push_names_a_gpu_type_unless_it_already_does(tmp_path):
    # Kernels pushed with only enable_gpu waited in Kaggle's default queue for hours.
    from parallax.pipelines.training.kaggle import with_accelerator

    gpu, cpu = tmp_path / "gpu", tmp_path / "cpu"
    for folder, on in ((gpu, True), (cpu, False)):
        folder.mkdir()
        (folder / "kernel-metadata.json").write_text(json.dumps({"id": "o/k", "enable_gpu": on}))
    assert with_accelerator(["kernels", "push", "-p", str(gpu)])[-2:] == ["--accelerator", "NvidiaTeslaT4"]
    assert with_accelerator(["kernels", "push", "-p", str(gpu), "--accelerator", "NvidiaTeslaP100"]).count("--accelerator") == 1
    assert "--accelerator" not in with_accelerator(["kernels", "push", "-p", str(cpu)])
    assert with_accelerator(["kernels", "status", "o/k"]) == ["kernels", "status", "o/k"]
