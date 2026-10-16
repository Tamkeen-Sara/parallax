"""Push notebooks/kaggle/parallax_m1_fall.ipynb to Kaggle, wait for it, download it, stage the bundle.

The kernel runs privately on the account the Kaggle CLI is logged in to, with internet on
(rtmlib downloads its ONNX models) and three inputs: Le2i, UR Fall and the private
``tamkeensara/parallax-code`` dataset that holds the Parallax wheel. It runs on a CPU session by
default, which does not count against the account's limit of two concurrent GPU sessions that
other training runs share. With ``--gpu`` it asks for a GPU and, if Kaggle refuses because both
GPU sessions are taken, waits until the other kernels finish.

Steps, each runnable on its own, from the repository root::

    python scripts/module1/run_fall_kernel.py push       # push a CPU session (add --gpu for a GPU)
    python scripts/module1/run_fall_kernel.py wait       # poll until the run completes or fails
    python scripts/module1/run_fall_kernel.py pull       # download the output and stage the bundle
    python scripts/module1/run_fall_kernel.py all        # the three in order

The bundle is staged, never promoted. The output, including the run log, lands in
``runs/kaggle/tamkeensara__parallax-m1-fall/output``.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

from parallax.pipelines.training.kaggle import KaggleCLI, build_metadata, download, find_bundle, parse_status, wait

REPO = Path(__file__).resolve().parents[2]
SLUG = "tamkeensara/parallax-m1-fall"
NOTEBOOK = REPO / "notebooks" / "kaggle" / "parallax_m1_fall.ipynb"
DATASETS = ["tuyenldvn/falldataset-imvia", "shahliza27/ur-fall-detection-dataset", "tamkeensara/parallax-code"]
RUN_DIR = REPO / "runs" / "kaggle" / SLUG.replace("/", "__")
BUSY = {"running", "queued", "new", "pending"}


def _say(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def other_running_kernels(cli: KaggleCLI, recent: int = 8) -> list[str]:
    """Slugs of this account's recent kernels, other than ours, that are queued or running."""
    owner = SLUG.split("/")[0]
    out = cli.run("kernels", "list", "--mine", "--sort-by", "dateRun", "--page-size", str(recent))
    slugs = [ln.split()[0] for ln in out.splitlines() if ln.startswith(owner + "/")]
    busy = []
    for s in slugs:
        if s == SLUG:
            continue
        try:
            if parse_status(cli.run("kernels", "status", s)) in BUSY:
                busy.append(s)
        except Exception as e:  # a kernel without a session (never run) has no status
            _say(f"status of {s} unavailable: {str(e)[:120]}")
    return busy


def push(cli: KaggleCLI, gpu: bool = False, poll: float = 120.0) -> None:
    """Push the kernel. A CPU session is pushed at once. For a GPU session the push is tried even
    when other kernels run, because a second GPU session may be free; if Kaggle refuses, wait."""
    if not gpu:
        _push_once(cli, gpu=False)
        return
    busy = other_running_kernels(cli)
    if busy:
        _say(f"also running on this account: {', '.join(busy)}; trying a second GPU session")
    try:
        _push_once(cli, gpu=True)
        return
    except Exception as e:
        if not busy:
            raise
        _say(f"Kaggle refused the push while another kernel runs: {str(e)[:300]}")
    while other_running_kernels(cli):
        _say("waiting for the shared GPU")
        time.sleep(poll)
    _push_once(cli, gpu=True)


def _push_once(cli: KaggleCLI, gpu: bool) -> None:
    folder = RUN_DIR / "push"
    shutil.rmtree(folder, ignore_errors=True)
    folder.mkdir(parents=True)
    meta = build_metadata(SLUG, dataset_sources=DATASETS, enable_gpu=gpu, enable_internet=True, is_private=True)
    meta["code_file"] = NOTEBOOK.name
    shutil.copy2(NOTEBOOK, folder / NOTEBOOK.name)
    (folder / "kernel-metadata.json").write_text(json.dumps(meta, indent=2))
    _say(f"pushing {SLUG} ({'GPU' if gpu else 'CPU'} session)")
    out = cli.run("kernels", "push", "-p", str(folder)).strip()
    print(out)
    # The CLI exits with 0 even when Kaggle refuses the push, for example at the GPU session limit.
    if "error" in out.lower() and "successfully" not in out.lower():
        raise RuntimeError(out)


def wait_done(cli: KaggleCLI) -> str:
    return wait(SLUG, poll_seconds=120.0, cli=cli, on_status=lambda st, t: _say(f"{SLUG}: {st} after {t / 60:.0f} min"))


def pull(cli: KaggleCLI) -> None:
    """Download the output and stage the bundle with ``parallax bundle import``, which also logs it."""
    import subprocess

    out = RUN_DIR / "output"
    shutil.rmtree(out, ignore_errors=True)
    download(SLUG, out, cli)
    _say(f"downloaded to {out}")
    bundle = find_bundle(out)
    exe = shutil.which("parallax", path=str(Path(sys.executable).parent)) or "parallax"
    subprocess.run([exe, "bundle", "import", str(bundle), "--note", f"kaggle:{SLUG}"], check=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["push", "wait", "pull", "all"])
    ap.add_argument("--gpu", action="store_true", help="ask for a GPU session instead of a CPU one")
    args = ap.parse_args()
    step = args.step
    cli = KaggleCLI(timeout=600.0)
    if step in ("push", "all"):
        push(cli, gpu=args.gpu)
    if step in ("wait", "all"):
        try:
            wait_done(cli)
        except Exception as e:
            _say(f"run did not complete: {e}")
            download(SLUG, RUN_DIR / "output", cli)
            sys.exit(1)
    if step in ("pull", "all"):
        pull(cli)
