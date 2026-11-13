"""Push, wait for and pull the Module 3 training kernel on Kaggle.

The kernel runs ``notebooks/kaggle/parallax_m3_search.ipynb`` privately on a GPU with Internet on,
with two datasets attached: ``tamkeensara/parallax-code`` (the Parallax wheel for the export cell)
and ``hoanggvo/rstpreid`` (RSTPReid in its original layout). Usage::

    python scripts/module3/kaggle_run.py push              # write the kernel folder and push it
    python scripts/module3/kaggle_run.py push --dry-run    # only write the folder
    python scripts/module3/kaggle_run.py wait
    python scripts/module3/kaggle_run.py pull              # bundle zip, metrics and log only
    python scripts/module3/kaggle_run.py push --variant v2 # the stronger recipe (ViT-B/16), its own kernel and folder

Kaggle's GPU quota is shared by every kernel of the account, so ``push`` refuses to start while
another kernel of the same owner is running, unless ``--force`` is given.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

from parallax.pipelines.training import kaggle as K

REPO = Path(__file__).resolve().parents[2]
SLUG = "tamkeensara/parallax-m3-search"
NOTEBOOK = REPO / "notebooks" / "kaggle" / "parallax_m3_search.ipynb"
DATASETS = ["tamkeensara/parallax-code", "hoanggvo/rstpreid"]
BASE = REPO / "runs" / "kaggle" / SLUG.replace("/", "__")


def running_kernels(cli: K.KaggleCLI, owner: str) -> list[str]:
    out = cli.run("kernels", "list", "--mine", "--page-size", "50", "--csv")
    slugs = [line.split(",", 1)[0] for line in out.splitlines()[1:] if line.startswith(f"{owner}/")]
    busy = []
    for slug in slugs:
        try:
            if K.status(slug, cli) in K.PENDING:
                busy.append(slug)
        except K.KaggleError:
            continue
    return busy


def push(dry_run: bool, force: bool) -> None:
    cli = K.KaggleCLI()
    if not dry_run and not force:
        busy = [s for s in running_kernels(cli, SLUG.split("/")[0]) if s != SLUG]
        if busy:
            raise SystemExit(f"another kernel is running on this account ({', '.join(busy)}); wait for it or pass --force")
    folder = BASE / "push"
    if folder.exists():
        shutil.rmtree(folder)
    folder.mkdir(parents=True)
    meta = K.build_metadata(SLUG, dataset_sources=DATASETS, enable_gpu=True, enable_internet=True, is_private=True)
    meta["code_file"] = NOTEBOOK.name
    shutil.copyfile(NOTEBOOK, folder / NOTEBOOK.name)
    (folder / "kernel-metadata.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta, indent=2))
    if not dry_run:
        print(cli.run("kernels", "push", "-p", str(folder)).strip())


def wait() -> None:
    final = K.wait(SLUG, poll_seconds=60, on_status=lambda st, t: print(f"{t / 60:6.1f} min  {st}", flush=True))
    print("final status:", final)


def pull() -> None:
    out = BASE / "output"
    out.mkdir(parents=True, exist_ok=True)
    K.KaggleCLI().run("kernels", "output", SLUG, "-p", str(out), "--file-pattern", r"(bundle_search_text_image\.zip|m3_metrics\.json|.*\.log)$")
    for p in sorted(out.rglob("*")):
        if p.is_file():
            print(f"{p.stat().st_size:>12}  {p.relative_to(out)}")


def use_variant(variant: str) -> None:
    """Point the module level settings at the version 2 notebook and its own kernel, so version 1 is untouched."""
    global SLUG, NOTEBOOK, BASE
    if variant == "v2":
        SLUG = "tamkeensara/parallax-m3-search-v2"
        NOTEBOOK = REPO / "notebooks" / "kaggle" / "parallax_m3_search_v2.ipynb"
        BASE = REPO / "runs" / "kaggle" / SLUG.replace("/", "__")


def main() -> None:
    ap = argparse.ArgumentParser(description="Module 3 Kaggle kernel")
    ap.add_argument("action", choices=["push", "wait", "pull"])
    ap.add_argument("--variant", choices=["v1", "v2"], default="v1")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    use_variant(args.variant)
    {"push": lambda: push(args.dry_run, args.force), "wait": wait, "pull": pull}[args.action]()


if __name__ == "__main__":
    sys.exit(main())
