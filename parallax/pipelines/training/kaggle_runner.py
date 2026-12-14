"""Run any notebook or script on Kaggle and keep a record of the run.

``parallax kaggle run <notebook>`` does the whole round trip for a notebook that is not a training
config (perception caches, data converters, component reproductions, smoke tests):

1. build a wheel of the code at the current commit (``git archive HEAD``, so uncommitted edits
   never reach Kaggle unless ``--include-uncommitted`` is given) and publish it as a new version of
   the private code dataset, which the run attaches;
2. put an install cell in front of the notebook (or install lines in front of a script) that
   installs that wheel and prints which commit it is;
3. push the kernel with the requested datasets, GPU and Internet settings, wait for it, and
   download its output into ``<out>/output``;
4. write ``<out>/run.json``: commit, code dataset, datasets, kernel version, start and end times,
   duration, status, the files that arrived, and the error when it failed. One line per run is
   also appended to ``runs/kaggle/index.jsonl``.

``parallax kaggle dataset create|version <folder>`` publishes a folder of derived public data as a
private Kaggle dataset. Campus data never goes to Kaggle (CLAUDE.md rule 3), so the command needs
``--data-class public`` stated every time, and it refuses a folder inside a footage root or one
whose manifest declares ``data_class: campus``.

The Kaggle calls go through ``KaggleCLI`` from ``kaggle.py``, whose subprocess runner the tests
replace.
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import sys
import tarfile
import time
from pathlib import Path
from typing import Any, Callable, Iterable, Optional

from parallax.core.footage import FootageGuard
from parallax.pipelines.training.kaggle import (
    ACCELERATORS,
    DATASET_SLUG_RE,
    KaggleCLI,
    KaggleError,
    KaggleQueued,
    _hint,
    build_metadata,
    check_slug,
    download,
    gpu_quota_left,
    publish_code,
    status,
    wait,
    wait_dataset_ready,
)

INDEX = Path("runs/kaggle/index.jsonl")
CODE_DATASET_NAME = "parallax-code"

BOOTSTRAP = '''# Added by parallax kaggle run: install the Parallax code attached as a Kaggle dataset.
import glob as _glob, json as _json, subprocess as _subprocess, sys as _sys
_wheels = sorted(_glob.glob("/kaggle/input/**/parallax-*.whl", recursive=True))
if not _wheels:
    raise RuntimeError("the parallax code dataset is not attached to this run")
_subprocess.run([_sys.executable, "-m", "pip", "install", "-q", "--no-deps", _wheels[-1]], check=True)
for _info in _glob.glob(_wheels[-1].rsplit("/", 1)[0] + "/BUILD.json"):
    print("parallax code build:", _json.load(open(_info)))
'''


def kaggle_username(cli: KaggleCLI) -> str:
    """The account the Kaggle CLI is signed in as."""
    out = cli.run("config", "view")
    m = re.search(r"username:\s*(\S+)", out)
    if not m or m.group(1).lower() == "none":
        raise KaggleError("could not tell which Kaggle account is signed in; pass --slug owner/name and --code-dataset owner/name")
    return m.group(1)


def kernel_name(text: str) -> str:
    """A valid kernel name from a file stem: lowercase letters, digits and hyphens."""
    name = re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")
    return (name or "notebook").ljust(3, "x")[:50]


def export_commit(repo_root: Path, dest: Path, ref: str = "HEAD") -> str:
    """Write the files of commit ``ref`` into ``dest`` and return the commit id."""
    commit = subprocess.run(["git", "-C", str(repo_root), "rev-parse", ref], capture_output=True, text=True, check=True).stdout.strip()
    dest.mkdir(parents=True, exist_ok=True)
    tar = dest.parent / f"{dest.name}.tar"
    subprocess.run(["git", "-C", str(repo_root), "archive", "--format=tar", "-o", str(tar), commit], check=True, capture_output=True)
    with tarfile.open(tar) as tf:
        try:
            tf.extractall(dest, filter="data")
        except TypeError:  # Python before 3.10.12 has no extraction filters; git archive output is trusted
            tf.extractall(dest)
    tar.unlink()
    return commit


def commit_wheel_builder(ref: str = "HEAD") -> Callable[[Path, Path], Path]:
    """A wheel builder for ``publish_code`` that builds from a commit, not the working tree."""

    def build(out_dir: Path, repo_root: Path) -> Path:
        src = out_dir.parent / f"{out_dir.name}_source"
        if src.exists():
            shutil.rmtree(src)
        export_commit(repo_root, src, ref)
        try:
            proc = subprocess.run([sys.executable, "-m", "pip", "wheel", str(src), "--no-deps", "-q", "-w", str(out_dir)], capture_output=True, text=True)
            wheels = sorted(out_dir.glob("parallax-*.whl"))
            if proc.returncode != 0 or not wheels:
                raise KaggleError(f"could not build the parallax wheel from {ref}: {(proc.stderr or proc.stdout).strip()[:600]}")
            return wheels[-1]
        finally:
            shutil.rmtree(src, ignore_errors=True)

    return build


def with_bootstrap(source: Path, dest_dir: Path) -> tuple[Path, str]:
    """Copy the notebook or script into ``dest_dir`` with the install step in front. Returns the
    written file and the Kaggle kernel type (``notebook`` or ``script``)."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    if source.suffix == ".ipynb":
        nb = json.loads(source.read_text(encoding="utf-8"))
        cell = {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": BOOTSTRAP.splitlines(keepends=True)}
        nb["cells"] = [cell, *nb.get("cells", [])]
        out = dest_dir / source.name
        out.write_text(json.dumps(nb, indent=1), encoding="utf-8")
        return out, "notebook"
    if source.suffix == ".py":
        out = dest_dir / source.name
        out.write_text(BOOTSTRAP + "\n" + source.read_text(encoding="utf-8"), encoding="utf-8")
        return out, "script"
    raise KaggleError(f"{source} is neither a notebook (.ipynb) nor a script (.py)")


def _kernel_version(push_output: str) -> Optional[int]:
    m = re.search(r"version\s+(\d+)", push_output, re.IGNORECASE)
    return int(m.group(1)) if m else None


def _files(folder: Path) -> list[dict[str, Any]]:
    if not folder.exists():
        return []
    return [{"path": p.relative_to(folder).as_posix(), "bytes": p.stat().st_size} for p in sorted(folder.rglob("*")) if p.is_file()]


def run_notebook(
    notebook: str | Path,
    datasets: Iterable[str] = (),
    gpu: bool = False,
    kernel_sources: Iterable[str] = (),
    file_pattern: Optional[str] = None,
    internet: bool = True,
    out: Optional[str | Path] = None,
    slug: Optional[str] = None,
    code_dataset: Optional[str] = None,
    include_uncommitted: bool = False,
    repo_root: str | Path = ".",
    poll_seconds: float = 30.0,
    timeout: float = 12 * 3600.0,
    cli: Optional[KaggleCLI] = None,
    code_builder: Optional[Callable[[Path, Path], Path]] = None,
    sleep: Callable[[float], None] = time.sleep,
    clock: Callable[[], float] = time.time,
    on_status: Optional[Callable[[str, float], None]] = None,
    index: Optional[Path] = INDEX,
    accelerator: str = ACCELERATORS[0],
    queue_failover_s: float = 600.0,
    max_pushes: int = 3,
    min_gpu_hours: float = 1.0,
) -> dict[str, Any]:
    """Run ``notebook`` on Kaggle and return the run record, which is also written to ``<out>/run.json``.
    ``kernel_sources`` attaches the output of earlier runs (owner/kernel) as inputs. ``file_pattern``
    downloads only the output files whose names match it (a regular expression), for runs whose
    output is too large for this machine; the log always comes back. A failed run still writes its
    record (status ``failed`` with the error and the downloaded log) and then raises ``KaggleError``.

    Three safeguards keep a run out of a long queue. A GPU run asks for an explicit GPU type
    (``accelerator``, the T4 by default) and is refused when less than ``min_gpu_hours`` of weekly
    quota is left. Every earlier run attached as a source must have finished. A kernel that is
    still queued after ``queue_failover_s`` seconds is deleted and pushed again on the next GPU
    type, up to ``max_pushes`` pushes in all; only a kernel this run created (version 1) is
    deleted, so a kernel with earlier versions never loses their output."""
    source = Path(notebook)
    if not source.is_file():
        raise KaggleError(f"no notebook at {source}")
    cli = cli or KaggleCLI()
    name = kernel_name(source.stem)
    out_dir = FootageGuard.for_roots().check_output(Path(out) if out else Path("runs/kaggle") / name)
    user = None
    if not slug or not code_dataset:
        user = kaggle_username(cli)
    slug = check_slug(slug or f"{user}/{name}")
    code_dataset = code_dataset or f"{user}/{CODE_DATASET_NAME}"
    if not DATASET_SLUG_RE.match(code_dataset):
        raise KaggleError(f"invalid code dataset slug '{code_dataset}'")
    sources = [d for d in dict.fromkeys([*datasets, code_dataset]) if d]
    record: dict[str, Any] = {
        "name": name, "notebook": source.as_posix(), "kernel": slug, "code_dataset": code_dataset, "datasets": sources,
        "kernel_sources": list(kernel_sources), "gpu": bool(gpu), "internet": bool(internet),
        "downloaded": file_pattern or "everything", "out_dir": out_dir.as_posix(), "status": "starting",
        "started_at": clock(), "accelerator": accelerator if gpu else None, "pushes": [],
        "queue_failover_s": queue_failover_s if gpu else None, "max_pushes": max_pushes,
    }

    def save() -> None:
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "run.json").write_text(json.dumps(record, indent=2))

    try:
        if gpu:
            if accelerator not in ACCELERATORS:
                raise KaggleError(f"unknown accelerator '{accelerator}'; one of {', '.join(ACCELERATORS)}")
            quota = gpu_quota_left(cli)
            if quota is not None and quota[0] < min_gpu_hours:
                raise KaggleError(f"only {quota[0]:.2f} h of weekly GPU quota is left (it refreshes {quota[1]}); "
                                  "a GPU run would queue or stop part way")
            record["gpu_quota_left_h"] = quota[0] if quota else None
        # Kaggle attaches only the output of a run that finished; an errored or unfinished source is
        # dropped at push time with a warning, and the kernel may then sit in the queue for hours.
        for k in record["kernel_sources"]:
            st = status(k, cli)
            if st != "complete":
                raise KaggleError(f"kernel source {k} is '{st}', not complete, so Kaggle cannot attach its output; "
                                  "rerun it or leave it out of the kernel sources")
        builder = code_builder or (None if include_uncommitted else commit_wheel_builder())
        code = publish_code(code_dataset, cli, repo_root=repo_root, builder=builder, sleep=sleep, source="working_tree" if include_uncommitted else "commit")
        # Every other attached dataset must be processed too, or the kernel can stay queued for hours.
        for d in sources:
            if d != code_dataset:
                wait_dataset_ready(d, cli, sleep=sleep, required=False)
        record["code"] = code["build"]
        record["commit"] = code["build"].get("commit")
        push_dir = out_dir / "push"
        if push_dir.exists():
            shutil.rmtree(push_dir)
        code_file, kernel_type = with_bootstrap(source, push_dir)
        # Kaggle derives the kernel's slug from its title, so the title is the slug's own name.
        meta = build_metadata(slug, dataset_sources=sources, enable_gpu=gpu, enable_internet=internet, title=slug.split("/", 1)[1],
                              kernel_sources=list(kernel_sources))
        meta.update({"code_file": code_file.name, "kernel_type": kernel_type})
        (push_dir / "kernel-metadata.json").write_text(json.dumps(meta, indent=2))
        _push(record, push_dir, accelerator if gpu else None, cli, clock)
        save()
    except KaggleError as e:
        record.update(status="failed", error=str(e))
    return _finish(record, out_dir, cli, poll_seconds, timeout, sleep, clock, on_status, index)


def _push(record: dict[str, Any], push_dir: Path, accelerator: Optional[str], cli: KaggleCLI, clock: Callable[[], float]) -> None:
    """Push the folder once, on ``accelerator`` when the run uses a GPU, and record the push."""
    args = ["kernels", "push", "-p", str(push_dir)] + (["--accelerator", accelerator] if accelerator else [])
    pushed = cli.run(*args)
    if "not valid kernel sources" in pushed.lower():
        raise KaggleError(f"Kaggle refused a kernel source: {pushed.strip()[:800]}")
    if "error" in pushed.lower() and "successfully" not in pushed.lower():
        raise KaggleError(f"kaggle kernels push reported a problem: {pushed.strip()[:800]}\n{_hint(pushed)}")
    version = _kernel_version(pushed)
    record.update(status="running", pushed_at=clock(), kernel_version=version, push_dir=push_dir.as_posix())
    record.setdefault("pushes", []).append({"at": record["pushed_at"], "accelerator": accelerator, "version": version})


def _wait_with_failover(record: dict[str, Any], cli: KaggleCLI, poll_seconds: float, timeout: float,
                        sleep: Callable[[float], None], on_status: Optional[Callable[[str, float], None]],
                        clock: Callable[[], float]) -> str:
    """Wait for the kernel; while it stays queued, delete it and push it again on the next GPU type."""
    slug = record["kernel"]
    limit = record.get("queue_failover_s")
    while True:
        pushes = record.get("pushes") or []
        # Only a kernel this run created is deleted: its first push made version 1.
        ours = bool(pushes) and pushes[0].get("version") == 1
        retry = bool(limit) and bool(record.get("push_dir")) and ours and len(pushes) < record.get("max_pushes", 1)
        try:
            return wait(slug, poll_seconds, timeout, cli, sleep=sleep, clock=clock, on_status=on_status,
                        queued_limit=limit if retry else 3600.0)
        except KaggleQueued:
            if not retry:
                raise
            used = pushes[-1].get("accelerator")
            nxt = ACCELERATORS[(ACCELERATORS.index(used) + 1) % len(ACCELERATORS)] if used in ACCELERATORS else ACCELERATORS[0]
            if on_status:
                on_status(f"still queued after {limit / 60:.0f} min; pushing again on {nxt}", 0.0)
            cli.run("kernels", "delete", slug, "-y")
            sleep(20)  # Kaggle needs a moment before the deleted slug can be pushed again
            _push(record, Path(record["push_dir"]), nxt, cli, clock)


def _finish(record: dict[str, Any], out_dir: Path, cli: KaggleCLI, poll_seconds: float, timeout: float,
            sleep: Callable[[float], None], clock: Callable[[], float], on_status: Optional[Callable[[str, float], None]],
            index: Optional[Path]) -> dict[str, Any]:
    """Wait for a pushed run, fetch its output (or the log of a failed run) and write the record."""
    slug = record["kernel"]
    file_pattern = None if record.get("downloaded") in (None, "everything") else record["downloaded"]
    if record["status"] == "running":
        try:
            record["status"] = _wait_with_failover(record, cli, poll_seconds, timeout, sleep, on_status, clock)
        except KaggleError as e:
            record.update(status="failed", error=str(e))
    if "pushed_at" in record:
        try:
            if file_pattern:
                (out_dir / "output").mkdir(parents=True, exist_ok=True)
                cli.run("kernels", "output", slug, "-p", str(out_dir / "output"), "--file-pattern", f"({file_pattern})" + r"|\.log$")
            else:
                download(slug, out_dir / "output", cli)
        except KaggleError as e:
            record.setdefault("error", f"could not download the output: {e}")
            if record["status"] == "complete":
                record["status"] = "failed"
    record["finished_at"] = clock()
    record["duration_s"] = round(record["finished_at"] - record["started_at"], 1)
    record["files"] = _files(out_dir / "output")
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "run.json").write_text(json.dumps(record, indent=2))
    if index is not None:
        index.parent.mkdir(parents=True, exist_ok=True)
        with index.open("a", encoding="utf-8") as f:
            f.write(json.dumps({k: record.get(k) for k in ("name", "kernel", "kernel_version", "commit", "datasets", "gpu", "status", "duration_s", "out_dir", "started_at")}) + "\n")
    if record["status"] != "complete":
        raise KaggleError(f"Kaggle run {slug} {record['status']}: {record.get('error', '')}. The record and any log are in {out_dir}.")
    return record


def resume(out: str | Path, slug: Optional[str] = None, poll_seconds: float = 30.0, timeout: float = 12 * 3600.0,
           cli: Optional[KaggleCLI] = None, sleep: Callable[[float], None] = time.sleep, clock: Callable[[], float] = time.time,
           on_status: Optional[Callable[[str, float], None]] = None, index: Optional[Path] = INDEX) -> dict[str, Any]:
    """Pick up a run that was pushed but not followed to the end (the laptop went to sleep, or the
    wait failed): wait for it, fetch its output and complete ``<out>/run.json``. ``slug`` corrects
    the kernel name when it differs from the record."""
    out_dir = Path(out)
    record = json.loads((out_dir / "run.json").read_text())
    if "pushed_at" not in record:
        raise KaggleError(f"the run in {out_dir} was never pushed; start it again with parallax kaggle run")
    if slug:
        record["kernel"] = check_slug(slug)
    record.update(status="running")
    record.pop("error", None)
    return _finish(record, out_dir, cli or KaggleCLI(), poll_seconds, timeout, sleep, clock, on_status, index)


# Derived datasets.

def declared_data_class(folder: Path) -> Optional[str]:
    """The ``data_class`` a folder's manifest or site file declares, if any; ``campus`` wins."""
    found: set[str] = set()
    for p in folder.rglob("*"):
        if p.suffix.lower() not in (".json", ".yaml", ".yml") or not p.is_file() or p.stat().st_size > 2_000_000:
            continue
        text = p.read_text(encoding="utf-8", errors="ignore")
        found.update(m.lower() for m in re.findall(r"[\"']?data_class[\"']?\s*:\s*[\"']?(campus|public)", text, re.IGNORECASE))
    return "campus" if "campus" in found else ("public" if found else None)


def check_publishable(folder: Path, data_class: str) -> Path:
    """Refuse anything that may be campus data. Returns the resolved folder."""
    if data_class != "public":
        raise KaggleError("only public data may go to Kaggle; campus data trains on the lab workstation only (pass --data-class public for public data)")
    folder = FootageGuard.for_roots().check_output(folder)
    if not folder.is_dir():
        raise KaggleError(f"{folder} is not a folder")
    if declared_data_class(folder) == "campus":
        raise KaggleError(f"{folder} contains a manifest that declares data_class: campus; campus data never goes to Kaggle")
    return folder


def publish_dataset(
    action: str,
    folder: str | Path,
    slug: str,
    data_class: str,
    private: bool = True,
    message: str = "",
    licence: str = "other",
    title: str = "",
    cli: Optional[KaggleCLI] = None,
) -> dict[str, Any]:
    """Create a Kaggle dataset from ``folder`` (``action`` ``create``) or publish a new version of it
    (``version``). Writes ``dataset-metadata.json`` when the folder has none; subfolders are zipped."""
    if action not in ("create", "version"):
        raise KaggleError("action must be create or version")
    if not DATASET_SLUG_RE.match(slug or ""):
        raise KaggleError(f"invalid dataset slug '{slug}'. Use owner/name with a lowercase name of 5 to 50 letters, digits and hyphens.")
    root = check_publishable(Path(folder), data_class)
    cli = cli or KaggleCLI()
    meta_file = root / "dataset-metadata.json"
    if meta_file.exists():
        meta = json.loads(meta_file.read_text(encoding="utf-8"))
        if meta.get("id") != slug:
            raise KaggleError(f"{meta_file} names {meta.get('id')}, not {slug}")
    else:
        meta = {"title": title or slug.split("/", 1)[1], "id": slug, "licenses": [{"name": licence}]}
        meta_file.write_text(json.dumps(meta, indent=2))
    if action == "create":
        args = ["datasets", "create", "-p", str(root), "-r", "zip"]
        if not private:
            args.append("--public")
    else:
        args = ["datasets", "version", "-p", str(root), "-r", "zip", "-m", message or "new version"]
    output = cli.run(*args)
    return {"slug": slug, "action": action, "private": private if action == "create" else None, "folder": root.as_posix(),
            "files": len(_files(root)) - 1, "output": output.strip()}
