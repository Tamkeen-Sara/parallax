"""Kaggle backend: push a training notebook, wait for it, download its output, import the bundle.

Everything goes through the official ``kaggle`` command line tool in a subprocess, so the
workstation needs ``pip install kaggle`` and an API token. The subprocess call is injectable
(``KaggleCLI(runner=...)``), which is how the unit tests exercise this module without the CLI.

The round trip, as ``run_remote`` performs it:

1. ``push``: build a folder with ``kernel-metadata.json`` and the notebook (the template in
   ``notebooks/kaggle/`` with the config embedded) and run ``kaggle kernels push -p <folder>``.
2. ``wait``: poll ``kaggle kernels status <slug>`` until the run is complete or has failed.
3. ``download``: ``kaggle kernels output <slug> -p <dir>`` fetches ``/kaggle/working`` and the log.
4. ``find_bundle``: locate the bundle zip in the downloaded files.
5. ``Registry.import_bundle``: validate and stage it.
"""

from __future__ import annotations

import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
import time
import zipfile
from pathlib import Path
from typing import Any, Callable, Iterable, Optional, Sequence

import yaml

from parallax.pipelines.training.notebook import NOTEBOOK_FILENAME, notebook_for_push, write_notebook

Runner = Callable[[Sequence[str], float], subprocess.CompletedProcess]

SLUG_RE = re.compile(r"^[A-Za-z0-9_\-]+/[a-z0-9][a-z0-9\-]{2,}$")
DONE = {"complete"}
FAILED = {"error", "cancelacknowledged", "cancelrequested", "cancelled", "canceled"}
PENDING = {"queued", "running", "new", "pending"}


class KaggleError(RuntimeError):
    pass


class KaggleQueued(KaggleError):
    """A kernel stayed queued past its limit; the runner may push it again on another GPU."""


# The GPU types a kernel can ask for, in the order the runner tries them. Without an explicit type
# Kaggle assigned its default, and those kernels sat queued for hours while a T4 started at once.
ACCELERATORS = ("NvidiaTeslaT4", "NvidiaTeslaP100")


def with_accelerator(args: Sequence[str]) -> list[str]:
    """Add ``--accelerator`` with the first GPU type to a ``kernels push`` whose metadata enables a
    GPU and that names no type itself, so every push in the code base (the runner, the training
    backend, the annotation batches and the module scripts) avoids Kaggle's default GPU queue."""
    a = list(args)
    if a[:2] != ["kernels", "push"] or "--accelerator" in a:
        return a
    folder = Path(a[a.index("-p") + 1]) if "-p" in a and a.index("-p") + 1 < len(a) else Path(".")
    try:
        meta = json.loads((folder / "kernel-metadata.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return a
    if meta.get("enable_gpu") and not meta.get("enable_tpu") and not meta.get("machine_shape"):
        a += ["--accelerator", ACCELERATORS[0]]
    return a


def gpu_quota_left(cli: "KaggleCLI") -> Optional[tuple[float, str]]:
    """Hours of weekly GPU quota left and when it refreshes, from ``kaggle quota``; ``None`` when
    the output cannot be read, so an unreadable answer never blocks a run."""
    try:
        out = cli.run("quota")
    except KaggleError:
        return None
    m = re.search(r"^\s*GPU\s+([\d.]+)h\s+([\d.]+)h\s+([\d.]+)h\s+(\S+)", out, re.MULTILINE)
    return (float(m.group(2)), m.group(4)) if m else None


def _default_runner(args: Sequence[str], timeout: float) -> subprocess.CompletedProcess:
    # UTF-8 mode for the kaggle CLI: on Windows Python otherwise writes files in the legacy code
    # page, and saving a kernel log that contains any non-ASCII character fails, losing the log.
    env = {**os.environ, "PYTHONUTF8": "1", "PYTHONIOENCODING": "utf-8"}
    return subprocess.run(list(args), capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=timeout, env=env)


def _credentials_present() -> bool:
    if os.environ.get("KAGGLE_USERNAME") and os.environ.get("KAGGLE_KEY"):
        return True
    if os.environ.get("KAGGLE_API_TOKEN"):
        return True
    dirs = [Path(os.environ["KAGGLE_CONFIG_DIR"])] if os.environ.get("KAGGLE_CONFIG_DIR") else []
    dirs += [Path.home() / ".kaggle", Path.home() / ".config" / "kaggle"]
    return any((d / "kaggle.json").is_file() or (d / "access_token").is_file() for d in dirs)


def _hint(text: str) -> str:
    t = text.lower()
    if "401" in t or "unauthorized" in t:
        return "Kaggle rejected the credentials. Create a new API token at kaggle.com/settings and save it as ~/.kaggle/kaggle.json (chmod 600)."
    if "403" in t or "forbidden" in t:
        return (
            "Kaggle refused the request. Common causes: the account has not verified a phone number "
            "(required for GPU and Internet), a dataset's rules were not accepted on the website, or the kernel belongs to someone else."
        )
    if "404" in t or "not found" in t:
        return "Kaggle could not find it. Check the slug (owner/kernel-name), the dataset slugs in dataset_sources, and that the kernel was pushed at least once."
    if "429" in t or "too many requests" in t:
        return "Kaggle is rate limiting. Increase --poll-seconds and try again in a few minutes."
    return "Run the same kaggle command by hand to see the full error."


class KaggleCLI:
    """A thin wrapper over the ``kaggle`` executable with clear errors."""

    def __init__(self, runner: Optional[Runner] = None, executable: str = "kaggle", check_credentials: bool = True, timeout: float = 900.0):
        self.runner = runner or _default_runner
        self.executable = executable
        self.check_credentials = check_credentials
        self.timeout = timeout
        self._checked = runner is not None and not check_credentials
        # Call the CLI as a module of this Python when it is installed here. A virtual environment
        # that was moved keeps console scripts such as kaggle.exe pointing at the old path, where
        # they fail without a word; the module form always uses the running interpreter.
        self._prefix = [executable]
        if runner is None and executable == "kaggle" and importlib.util.find_spec("kaggle") is not None:
            self._prefix = [sys.executable, "-m", "kaggle.cli"]

    def ensure_available(self) -> None:
        if self._checked:
            return
        if self.runner is _default_runner and len(self._prefix) == 1 and shutil.which(self.executable) is None:
            raise KaggleError(
                f"the '{self.executable}' command was not found. Install it on this machine with: pip install kaggle "
                "(or pip install 'parallax[data]'), then open a new shell."
            )
        if self.check_credentials and not _credentials_present():
            raise KaggleError(
                "no Kaggle API credentials found. Create a token at kaggle.com/settings (API, Create New Token) and "
                "save it as ~/.kaggle/kaggle.json with chmod 600, or set KAGGLE_USERNAME and KAGGLE_KEY."
            )
        self._checked = True

    def run(self, *args: str, timeout: Optional[float] = None) -> str:
        self.ensure_available()
        cmd = [*self._prefix, *with_accelerator(args)]
        try:
            proc = self.runner(cmd, timeout or self.timeout)
        except FileNotFoundError as e:
            raise KaggleError(f"could not run '{self.executable}': {e}. Install it with: pip install kaggle") from e
        except subprocess.TimeoutExpired as e:
            raise KaggleError(f"'{' '.join(cmd)}' timed out after {e.timeout} seconds") from e
        out = (proc.stdout or "") + (proc.stderr or "")
        if proc.returncode != 0:
            raise KaggleError(f"'{' '.join(cmd)}' failed with exit code {proc.returncode}: {out.strip()[:800]}\n{_hint(out)}")
        return out


def check_slug(slug: str) -> str:
    if not SLUG_RE.match(slug or ""):
        raise KaggleError(
            f"invalid kernel slug '{slug}'. Use owner/kernel-name with a lowercase name of letters, digits and hyphens, "
            "for example tamkeensara/parallax-reid-train."
        )
    return slug


def build_metadata(
    kernel_slug: str,
    dataset_sources: Iterable[str] = (),
    competition_sources: Iterable[str] = (),
    enable_gpu: bool = True,
    enable_internet: bool = True,
    title: str = "",
    kernel_sources: Iterable[str] = (),
    model_sources: Iterable[str] = (),
    machine_shape: Optional[str] = None,
    is_private: bool = True,
) -> dict[str, Any]:
    """The ``kernel-metadata.json`` Kaggle expects.

    Kaggle derives the slug from the title, so the default title is the kernel name itself,
    which always maps back to the same slug.
    """
    check_slug(kernel_slug)
    meta: dict[str, Any] = {
        "id": kernel_slug,
        "title": title or kernel_slug.split("/", 1)[1],
        "code_file": NOTEBOOK_FILENAME,
        "language": "python",
        "kernel_type": "notebook",
        "is_private": is_private,
        "enable_gpu": bool(enable_gpu),
        "enable_tpu": False,
        "enable_internet": bool(enable_internet),
        "dataset_sources": list(dataset_sources),
        "competition_sources": list(competition_sources),
        "kernel_sources": list(kernel_sources),
        "model_sources": list(model_sources),
    }
    if machine_shape:
        meta["machine_shape"] = machine_shape
    return meta


DATASET_SLUG_RE = re.compile(r"^[A-Za-z0-9_\-]+/[a-z0-9][a-z0-9\-]{4,49}$")


def _build_wheel(out_dir: Path, repo_root: Path) -> Path:
    import sys

    proc = subprocess.run([sys.executable, "-m", "pip", "wheel", str(repo_root), "--no-deps", "-q", "-w", str(out_dir)], capture_output=True, text=True)
    wheels = sorted(out_dir.glob("parallax-*.whl"))
    if proc.returncode != 0 or not wheels:
        raise KaggleError(f"could not build the parallax wheel: {(proc.stderr or proc.stdout).strip()[:600]}")
    return wheels[-1]


def _git_state(repo_root: Path) -> dict[str, Any]:
    def git(*args: str) -> str:
        try:
            return subprocess.run(["git", "-C", str(repo_root), *args], capture_output=True, text=True, timeout=30).stdout.strip()
        except (OSError, subprocess.TimeoutExpired):
            return ""

    return {"commit": git("rev-parse", "HEAD") or None, "uncommitted_changes": bool(git("status", "--porcelain"))}


def wait_dataset_ready(dataset_slug: str, cli: KaggleCLI, poll_seconds: float = 10.0, timeout: float = 900.0,
                       sleep: Callable[[float], None] = time.sleep, required: bool = True) -> Optional[str]:
    """Wait until Kaggle has processed a dataset. A kernel pushed while one of its datasets is still
    being processed can sit queued for hours with no error (D2, 8 December 2026). With
    ``required`` false, a dataset whose status cannot be read (another owner's public dataset) is
    skipped and None returned."""
    start = time.monotonic()
    while True:
        try:
            st = cli.run("datasets", "status", dataset_slug).strip().lower()
        except KaggleError:
            if required:
                raise
            return None
        if "ready" in st:
            return st
        if "error" in st:
            raise KaggleError(f"Kaggle could not process the dataset {dataset_slug}: {st}")
        if time.monotonic() - start > timeout:
            raise KaggleError(f"the dataset {dataset_slug} was still '{st}' after {timeout:.0f} seconds")
        sleep(poll_seconds)


def publish_code(
    dataset_slug: str,
    cli: Optional[KaggleCLI] = None,
    repo_root: str | Path = ".",
    work_dir: Optional[str | Path] = None,
    builder: Optional[Callable[[Path, Path], Path]] = None,
    wait_ready: bool = True,
    poll_seconds: float = 10.0,
    timeout: float = 900.0,
    sleep: Callable[[float], None] = time.sleep,
    source: str = "working_tree",
    settle_seconds: float = 90.0,
) -> dict[str, Any]:
    """Upload a wheel of the local code as a new version of a private Kaggle dataset.

    ``source`` says what the builder built from: ``working_tree`` (the default builder, edits
    included) or ``commit`` (a builder that exports the commit, so the wheel is exactly that commit
    whatever the working tree holds).

    The kernel attaches this dataset and installs the wheel, so a run on Kaggle uses exactly the
    code on this machine, committed or not, and the repository can stay private. ``BUILD.json``
    beside the wheel records the commit and whether there were uncommitted changes, and the
    notebook prints it, so every training log says which code produced the bundle. The dataset is
    created private on first use. Pushing waits until Kaggle has processed the new version, since
    a kernel started earlier would attach the previous one. Right after an upload Kaggle still
    reports the previous version as ``ready``, so the first status check comes only after
    ``settle_seconds``. Without that pause a kernel pushed at once sat queued for hours (D2, 8
    December 2026).
    """
    if not DATASET_SLUG_RE.match(dataset_slug or ""):
        raise KaggleError(f"invalid code dataset slug '{dataset_slug}'. Use owner/name with a lowercase name of 5 to 50 letters, digits and hyphens, for example tamkeensara/parallax-code.")
    cli = cli or KaggleCLI()
    root = Path(repo_root).resolve()
    folder = Path(work_dir) if work_dir else Path("runs/kaggle/code") / dataset_slug.replace("/", "__")
    if folder.exists():
        shutil.rmtree(folder)
    folder.mkdir(parents=True)
    wheel = (builder or _build_wheel)(folder, root)
    build = {"wheel": wheel.name, "built_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), **_git_state(root), "source": source}
    if source == "commit":
        build["uncommitted_changes"] = False
    (folder / "BUILD.json").write_text(json.dumps(build, indent=2))
    name = dataset_slug.split("/", 1)[1]
    (folder / "dataset-metadata.json").write_text(json.dumps({"title": name, "id": dataset_slug, "licenses": [{"name": "other"}]}, indent=2))
    message = f"code {build['commit'][:10] if build['commit'] else 'unknown'}{' plus uncommitted changes' if build['uncommitted_changes'] else ''}"
    # Kaggle answers a status request for a dataset that does not exist yet with 403, not 404,
    # so both mean "create it". A real permission problem then surfaces from the create call.
    try:
        cli.run("datasets", "status", dataset_slug)
        exists = True
    except KaggleError as e:
        text = str(e).lower()
        if not any(s in text for s in ("404", "not found", "403", "forbidden")):
            raise
        exists = False
    if exists:
        out = cli.run("datasets", "version", "-p", str(folder), "-m", message)
    else:
        out = cli.run("datasets", "create", "-p", str(folder))
    if wait_ready:
        sleep(settle_seconds)
        wait_dataset_ready(dataset_slug, cli, poll_seconds, timeout, sleep)
    return {"dataset": dataset_slug, "created": not exists, "folder": str(folder), "build": build, "output": out.strip()}


def push(
    config_path: str | Path,
    kernel_slug: str,
    dataset_sources: Optional[Iterable[str]] = None,
    competition_sources: Optional[Iterable[str]] = None,
    enable_gpu: bool = True,
    enable_internet: bool = True,
    work_dir: Optional[str | Path] = None,
    cli: Optional[KaggleCLI] = None,
    repo_url: Optional[str] = None,
    repo_ref: Optional[str] = None,
    hf_repo: str = "",
    dry_run: bool = False,
    overrides: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    """Write the kernel folder and push it. Returns the slug, folder, metadata and CLI output.

    Dataset and competition sources default to the ``kaggle`` section of the config. Without
    overrides the config file is embedded verbatim, comments included. With overrides (dotted
    keys such as ``{"epochs": 5}``) the merged config is embedded as plain YAML instead.
    """
    from parallax.pipelines.training.config import load_config_text, set_dotted

    config_path = Path(config_path)
    text = config_path.read_text()
    if overrides:
        data = yaml.safe_load(text) or {}
        for k, v in overrides.items():
            set_dotted(data, k, v)
        listed = ", ".join(f"{k}={v}" for k, v in overrides.items())
        text = f"# Generated from {config_path.name} with overrides: {listed}\n" + yaml.safe_dump(data, sort_keys=False)
    cfg = load_config_text(text)
    ks = cfg.kaggle
    sources = list(ks.dataset_sources if dataset_sources is None else dataset_sources)
    if ks.code_dataset and ks.code_dataset not in sources:
        sources.append(ks.code_dataset)
    meta = build_metadata(
        kernel_slug,
        dataset_sources=sources,
        competition_sources=ks.competition_sources if competition_sources is None else competition_sources,
        enable_gpu=enable_gpu,
        enable_internet=enable_internet,
        title=ks.title,
        kernel_sources=ks.kernel_sources,
        model_sources=ks.model_sources,
        machine_shape=ks.machine_shape,
    )
    folder = Path(work_dir) if work_dir else Path("runs/kaggle") / kernel_slug.replace("/", "__") / "push"
    if folder.exists():
        shutil.rmtree(folder)
    folder.mkdir(parents=True)
    nb = notebook_for_push(text, repo_url or ks.repo_url, repo_ref or ks.repo_ref, hf_repo)
    write_notebook(nb, folder / NOTEBOOK_FILENAME)
    (folder / "kernel-metadata.json").write_text(json.dumps(meta, indent=2))
    output = ""
    if not dry_run:
        output = (cli or KaggleCLI()).run("kernels", "push", "-p", str(folder))
        if "error" in output.lower() and "successfully" not in output.lower():
            raise KaggleError(f"kaggle kernels push reported a problem: {output.strip()[:800]}\n{_hint(output)}")
    return {"slug": kernel_slug, "folder": str(folder), "metadata": meta, "config_hash": cfg.config_hash, "output": output.strip()}


def parse_status(output: str) -> str:
    """Normalise ``kaggle kernels status`` output to one lowercase word.

    Older CLI versions print ``... has status "complete"``; newer ones print
    ``... has status "KernelWorkerStatus.COMPLETE"``. Both become ``complete``.
    """
    m = re.search(r'status\s+"([^"]+)"', output)
    raw = m.group(1) if m else output.strip().split()[-1] if output.strip() else ""
    word = raw.split(".")[-1].strip().lower().replace("_", "")
    return word


_TRANSIENT = ("getaddrinfo", "connection", "timed out", "timeout", "temporarily", "502", "503", "504", "429", "too many requests", "name resolution", "max retries")


def _transient(text: str) -> bool:
    """True for network and server-side errors worth retrying, as opposed to a wrong slug or credentials."""
    t = text.lower()
    return any(s in t for s in _TRANSIENT) and not any(s in t for s in ("401", "403", "404"))


def status(slug: str, cli: Optional[KaggleCLI] = None) -> str:
    return parse_status((cli or KaggleCLI()).run("kernels", "status", check_slug(slug)))


def wait(
    slug: str,
    poll_seconds: float = 60.0,
    timeout: float = 12 * 3600.0,
    cli: Optional[KaggleCLI] = None,
    sleep: Callable[[float], None] = time.sleep,
    clock: Callable[[], float] = time.monotonic,
    on_status: Optional[Callable[[str, float], None]] = None,
    max_transient_failures: int = 10,
    queued_limit: Optional[float] = 3600.0,
) -> str:
    """Poll until the kernel completes. Returns ``complete``; raises ``KaggleError`` on failure or timeout.

    A kernel that is still ``queued`` after ``queued_limit`` seconds is reported as stuck rather
    than waited on for the whole timeout. The two causes seen so far are a kernel pushed before
    its code dataset version finished processing, and stale queued versions holding the
    account's two GPU sessions. ``None`` waits on a queue without limit."""
    cli = cli or KaggleCLI()
    start = clock()
    last = ""
    failures = 0
    while True:
        # A run lasts hours, so a dropped connection or DNS failure on one poll must not end the
        # wait; the kernel keeps running on Kaggle. Only repeated failures in a row give up.
        try:
            st = status(slug, cli)
            failures = 0
        except KaggleError as e:
            if not _transient(str(e)) or failures >= max_transient_failures:
                raise
            failures += 1
            if on_status:
                on_status(f"network error, retrying ({failures}/{max_transient_failures})", clock() - start)
            sleep(poll_seconds)
            continue
        elapsed = clock() - start
        if on_status and st != last:
            on_status(st, elapsed)
        last = st
        if st in DONE:
            return st
        if st == "queued" and queued_limit is not None and elapsed >= queued_limit:
            raise KaggleQueued(
                f"kernel {slug} is still queued after {elapsed / 60:.0f} minutes. Check Your Work on kaggle.com for other "
                "queued or running GPU versions (the account holds at most two GPU sessions, queued ones included). "
                f"If none, delete the kernel (kaggle kernels delete -y {slug}) and push its push folder again with "
                "kaggle kernels push -p <run dir>/push once the code dataset shows ready."
            )
        if st in FAILED:
            raise KaggleError(
                f"kernel {slug} finished with status '{st}'. Download its log with: "
                f"parallax train kaggle-pull --slug {slug} (the log is the .log file in the output folder)."
            )
        if st not in PENDING:
            raise KaggleError(f"unexpected status '{st}' for kernel {slug}; check it on kaggle.com")
        if elapsed >= timeout:
            raise KaggleError(f"kernel {slug} still '{st}' after {elapsed:.0f} seconds; giving up. It keeps running on Kaggle; pull it later.")
        sleep(poll_seconds)


def download(slug: str, out_dir: str | Path, cli: Optional[KaggleCLI] = None) -> Path:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (cli or KaggleCLI()).run("kernels", "output", check_slug(slug), "-p", str(out))
    return out


def _zip_has_manifest(p: Path) -> bool:
    try:
        with zipfile.ZipFile(p) as zf:
            return any(n == "manifest.json" or n.endswith("/manifest.json") for n in zf.namelist())
    except zipfile.BadZipFile:
        return False


def find_bundle(out_dir: str | Path) -> Path:
    """Locate the bundle in downloaded output: ``bundle.zip`` first, then any zip or folder with a manifest."""
    out = Path(out_dir)
    exact = sorted(out.rglob("bundle.zip"), key=lambda p: p.stat().st_mtime, reverse=True)
    for p in exact:
        if _zip_has_manifest(p):
            return p
    zips = sorted((p for p in out.rglob("*.zip") if _zip_has_manifest(p)), key=lambda p: p.stat().st_mtime, reverse=True)
    if zips:
        return zips[0]
    manifests = sorted(out.rglob("manifest.json"), key=lambda p: p.stat().st_mtime, reverse=True)
    if manifests:
        return manifests[0].parent
    logs = [p.name for p in out.glob("*.log")]
    raise KaggleError(
        f"no bundle found in {out}. The notebook probably failed before export_bundle ran"
        + (f"; read the log: {', '.join(logs)}" if logs else "")
        + "."
    )


def pull(slug: str, out_dir: str | Path, registry=None, log=None, cli: Optional[KaggleCLI] = None, note: str = "") -> dict[str, Any]:
    """Download a finished kernel's output, find the bundle and, if a registry is given, import it."""
    out = download(slug, out_dir, cli)
    bundle = find_bundle(out)
    result: dict[str, Any] = {"slug": slug, "out_dir": str(out), "bundle": str(bundle)}
    if registry is not None:
        imported = registry.import_bundle(bundle, note=note or f"kaggle:{slug}")
        result["imported"] = imported
        if log is not None:
            log.append("bundle_imported", actor="kaggle", payload={"slug": slug, "source": str(bundle), **imported})
    return result


def run_remote(
    config_path: str | Path,
    kernel_slug: str,
    dataset_sources: Optional[Iterable[str]] = None,
    competition_sources: Optional[Iterable[str]] = None,
    enable_gpu: bool = True,
    enable_internet: bool = True,
    registry=None,
    log=None,
    out_dir: Optional[str | Path] = None,
    poll_seconds: float = 60.0,
    timeout: float = 12 * 3600.0,
    cli: Optional[KaggleCLI] = None,
    sleep: Callable[[float], None] = time.sleep,
    on_status: Optional[Callable[[str, float], None]] = None,
    hf_repo: str = "",
    overrides: Optional[dict[str, Any]] = None,
    sync_code: bool = True,
    code_builder: Optional[Callable[[Path, Path], Path]] = None,
) -> dict[str, Any]:
    """Publish the code (when kaggle.code_dataset is set), push, wait, download, find the bundle and import it."""
    cli = cli or KaggleCLI()
    base = Path(out_dir) if out_dir else Path("runs/kaggle") / kernel_slug.replace("/", "__")
    code = sync_code_for(config_path, cli, log, sleep=sleep, builder=code_builder) if sync_code else None
    pushed = push(
        config_path, kernel_slug, dataset_sources, competition_sources, enable_gpu, enable_internet,
        work_dir=base / "push", cli=cli, hf_repo=hf_repo, overrides=overrides,
    )
    if log is not None:
        log.append("kaggle_push", actor="kaggle", payload={k: pushed[k] for k in ("slug", "config_hash", "folder")})
    try:
        final = wait(kernel_slug, poll_seconds, timeout, cli, sleep=sleep, on_status=on_status)
    except KaggleError:
        # Fetch the log so the failure can be read locally, then re-raise.
        try:
            download(kernel_slug, base / "output", cli)
        except KaggleError:
            pass
        raise
    pulled = pull(kernel_slug, base / "output", registry, log, cli)
    return {"code": code, "push": pushed, "status": final, **pulled}


def sync_code_for(
    config_path: str | Path,
    cli: KaggleCLI,
    log=None,
    sleep: Callable[[float], None] = time.sleep,
    builder: Optional[Callable[[Path, Path], Path]] = None,
) -> Optional[dict[str, Any]]:
    """Publish the code dataset named in the config's kaggle section; None when it names none."""
    from parallax.pipelines.training.config import load_config

    ds = load_config(config_path).kaggle.code_dataset
    if not ds:
        return None
    code = publish_code(ds, cli, sleep=sleep, builder=builder)
    if log is not None:
        log.append("kaggle_code_published", actor="kaggle", payload={"dataset": ds, **code["build"]})
    return code
