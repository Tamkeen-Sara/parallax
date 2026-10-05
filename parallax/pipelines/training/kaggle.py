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

import json
import os
import re
import shutil
import subprocess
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


def _default_runner(args: Sequence[str], timeout: float) -> subprocess.CompletedProcess:
    return subprocess.run(list(args), capture_output=True, text=True, timeout=timeout)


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

    def ensure_available(self) -> None:
        if self._checked:
            return
        if self.runner is _default_runner and shutil.which(self.executable) is None:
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
        cmd = [self.executable, *args]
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
    meta = build_metadata(
        kernel_slug,
        dataset_sources=ks.dataset_sources if dataset_sources is None else dataset_sources,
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
) -> str:
    """Poll until the kernel completes. Returns ``complete``; raises ``KaggleError`` on failure or timeout."""
    cli = cli or KaggleCLI()
    start = clock()
    last = ""
    while True:
        st = status(slug, cli)
        elapsed = clock() - start
        if on_status and st != last:
            on_status(st, elapsed)
        last = st
        if st in DONE:
            return st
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
) -> dict[str, Any]:
    """Push, wait, download, find the bundle and import it into the registry."""
    cli = cli or KaggleCLI()
    base = Path(out_dir) if out_dir else Path("runs/kaggle") / kernel_slug.replace("/", "__")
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
    return {"push": pushed, "status": final, **pulled}
