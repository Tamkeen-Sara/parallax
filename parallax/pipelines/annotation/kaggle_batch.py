"""Run the proposer and judge models on Kaggle GPUs, for public data only.

Kaggle notebooks cannot serve an endpoint to the lab, and annotation is offline anyway, so model
proposals for public datasets are made in batches:

1. ``export_batch`` writes a folder with the Event Records, the task specs, their prompts and any
   images the models need. It refuses any record that is not ``public``.
2. ``run_remote`` uploads the folder as a private Kaggle dataset, pushes a script kernel that
   installs this repository's code (the wheel published by ``publish_code``) and runs
   ``answer_batch`` on a GPU, waits, and downloads ``answers.jsonl``.
3. ``parallax annotate run --answers answers.jsonl`` replays those answers through the engine with
   the ``recorded`` backend, so the store, the judge rules, routing and the event log are exactly
   as if the model had run locally.

On the lab workstation the same specs run with the ``transformers`` or ``openai_compatible``
backend directly, which is how campus data is handled. ``answer_batch`` also refuses campus
records itself, so a mistake upstream still cannot send campus data through Kaggle.
"""

from __future__ import annotations

import json
import shutil
import time
from pathlib import Path
from typing import Any, Callable, Iterable, Optional

import cv2

from parallax.pipelines.annotation import rules as _rules  # noqa: F401  (registers rule proposers)
from parallax.pipelines.annotation.backends import CampusDataRefused, RuleBackend, TransformersBackend, check_location
from parallax.pipelines.annotation.event_record import view_of
from parallax.pipelines.annotation.judge import VERDICTS, independent_mode
from parallax.pipelines.annotation.spec import LabelTaskSpec, load_spec
from parallax.pipelines.data.common import read_jsonl, write_json, write_jsonl

SCRIPT_FILE = "run_batch.py"


def export_batch(specs: Iterable[LabelTaskSpec], records: list[dict[str, Any]], out_dir: str | Path,
                 images: Optional[Callable[[dict[str, Any]], list[Any]]] = None, prompt_dir: str | Path = "configs/annotation/prompts") -> dict[str, Any]:
    """Write a batch folder. Every record must be public; images are saved as JPEG files."""
    campus = [r["record_id"] for r in records if r.get("data_class") != "public"]
    if campus:
        raise CampusDataRefused(f"{len(campus)} records are not public data (first: {campus[0]}); campus-derived "
                                "records are never exported for Kaggle")
    out = Path(out_dir)
    if out.exists():
        shutil.rmtree(out)
    (out / "tasks").mkdir(parents=True)
    (out / "prompts").mkdir()
    specs = list(specs)
    for s in specs:
        shutil.copy(s.path, out / "tasks" / s.path.name)
        for step in (s.proposer, s.judge):
            if step and step.prompt:
                src = Path(step.prompt) if Path(step.prompt).exists() else Path(prompt_dir) / step.prompt
                shutil.copy(src, out / "prompts" / Path(step.prompt).name)
    n_images = 0
    rows = []
    for r in records:
        files = []
        for i, img in enumerate(images(r) if images else []):
            name = f"images/{r['record_id']}_{i}.jpg"
            (out / "images").mkdir(exist_ok=True)
            cv2.imwrite(str(out / name), img, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
            files.append(name)
            n_images += 1
        rows.append({**r, "batch_images": files})
    write_jsonl(out / "records.jsonl", rows)
    manifest = {"tasks": [s.name for s in specs], "records": len(rows), "images": n_images,
                "data_class": "public", "created_at": time.time()}
    write_json(out / "batch.json", manifest)
    return {**manifest, "dir": str(out)}


def answer_batch(batch_dir: str | Path, out_path: str | Path, device: str = "cuda",
                 backend: Optional[Any] = None) -> dict[str, int]:
    """Run each task's model proposer and model judge over the batch and write recorded answers.

    This is the function the Kaggle kernel calls. Rule proposals are computed here only so a model judge
    has a proposal to judge; the engine recomputes them locally when the answers are imported.
    """
    d = Path(batch_dir)
    specs = [load_spec(p) for p in sorted((d / "tasks").glob("*.yaml"))]
    records = read_jsonl(d / "records.jsonl")
    model = backend or TransformersBackend(device)
    counts = {"proposer": 0, "judge": 0, "refused": 0}
    answers = []
    for spec in specs:
        for step in (spec.proposer, spec.judge):
            if step and step.prompt:
                step.prompt = str(d / "prompts" / Path(step.prompt).name)
        labels = spec.label_space if spec.label_type != "description" else []
        for r in records:
            try:
                check_location(r)
                if r.get("data_class") != "public":
                    raise CampusDataRefused(f"record {r['record_id']} is not public")
            except CampusDataRefused:
                counts["refused"] += 1
                continue
            imgs = [cv2.imread(str(d / f)) for f in r.get("batch_images") or []]
            view = view_of(r, spec.requires)
            proposal = None
            if spec.proposer.backend in ("transformers", "openai_compatible"):
                proposal = model.run(spec.proposer, view, r, labels + (["unsure"] if labels else []), "proposer", imgs, spec.name)
                answers.append({"task": spec.name, "record_id": r["record_id"], "role": "proposer", "output": proposal})
                counts["proposer"] += 1
            elif spec.proposer.backend == "rule":
                # A rule proposal is recomputed locally on import; here it only gives the model judge something to judge.
                proposal = RuleBackend().run(spec.proposer, view, r, labels + (["unsure"] if labels else []), "proposer", None, spec.name)
            if spec.judge is not None and spec.judge.backend in ("transformers", "openai_compatible") and proposal:
                if independent_mode(spec):
                    # The judge answers the task question without seeing the proposal; the engine compares.
                    verdict = model.run(spec.judge, view, r, [*spec.label_space, "unsure"], "proposer", imgs, spec.name)
                else:
                    jview = {**view, "proposal.label": proposal["label"], "proposal.reason": proposal.get("reason", "")}
                    verdict = model.run(spec.judge, jview, r, list(VERDICTS), "judge", imgs, spec.name)
                answers.append({"task": spec.name, "record_id": r["record_id"], "role": "judge", "output": verdict})
                counts["judge"] += 1
    write_jsonl(out_path, answers)
    return counts


KERNEL_SCRIPT = '''"""Parallax annotation batch on a Kaggle GPU. Public data only; written by parallax annotate kaggle-run."""
import glob, json, os, subprocess, sys
# Kaggle mounts attached datasets under /kaggle/input, and the layout below it has changed over
# time, so the wheel and the batch are found by searching rather than by a fixed path.
wheels = sorted(glob.glob("/kaggle/input/**/parallax-*.whl", recursive=True))
if not wheels:
    sys.exit("no parallax wheel under /kaggle/input; attach the code dataset {code_slug}")
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-deps", wheels[-1]], check=True)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "transformers>=4.57", "accelerate", "pydantic>=2.6", "typer", "sqlalchemy", "httpx", "python-dotenv", "av"], check=True)
batches = [os.path.dirname(p) for p in glob.glob("/kaggle/input/**/batch.json", recursive=True)]
if not batches:
    sys.exit("no batch.json under /kaggle/input; attach the batch dataset {batch_slug}")
from parallax.pipelines.annotation.kaggle_batch import answer_batch
for b in glob.glob("/kaggle/input/**/BUILD.json", recursive=True)[:1]:
    print(open(b).read())
counts = answer_batch(batches[0], "/kaggle/working/answers.jsonl")
print(json.dumps(counts))
'''


def kernel_folder(batch_slug: str, code_slug: str, kernel_slug: str, out_dir: str | Path) -> Path:
    from parallax.pipelines.training.kaggle import check_slug

    check_slug(kernel_slug)
    out = Path(out_dir)
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    (out / SCRIPT_FILE).write_text(KERNEL_SCRIPT.format(code_slug=code_slug, batch_slug=batch_slug), encoding="utf-8")
    meta = {"id": kernel_slug, "title": kernel_slug.split("/", 1)[1], "code_file": SCRIPT_FILE, "language": "python",
            "kernel_type": "script", "is_private": True, "enable_gpu": True, "enable_tpu": False, "enable_internet": True,
            "dataset_sources": [batch_slug, code_slug], "competition_sources": [], "kernel_sources": [], "model_sources": []}
    (out / "kernel-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return out


def run_remote(batch_dir: str | Path, batch_slug: str, code_slug: str, kernel_slug: str, out_dir: str | Path,
               cli: Optional[Any] = None, publish: bool = True, wait_seconds: float = 6 * 3600) -> dict[str, Any]:
    """Upload the batch and the code, run the kernel, and download ``answers.jsonl``."""
    from parallax.pipelines.training.kaggle import KaggleCLI, download, publish_code, wait

    cli = cli or KaggleCLI()
    manifest = json.loads((Path(batch_dir) / "batch.json").read_text())
    if manifest.get("data_class") != "public":
        raise CampusDataRefused("only a public batch may be uploaded to Kaggle")
    if publish:
        publish_code(code_slug, cli=cli)
    (Path(batch_dir) / "dataset-metadata.json").write_text(json.dumps(
        {"title": batch_slug.split("/", 1)[1], "id": batch_slug, "licenses": [{"name": "other"}]}), encoding="utf-8")
    try:
        cli.run("datasets", "status", batch_slug)
        cli.run("datasets", "version", "-p", str(batch_dir), "-m", "annotation batch", "--dir-mode", "zip")
    except Exception:
        cli.run("datasets", "create", "-p", str(batch_dir), "--dir-mode", "zip")
    folder = kernel_folder(batch_slug, code_slug, kernel_slug, Path(out_dir) / "kernel")
    cli.run("kernels", "push", "-p", str(folder))
    final = wait(kernel_slug, cli=cli, timeout=wait_seconds)
    got = download(kernel_slug, Path(out_dir) / "output", cli=cli)
    answers = next(Path(got).rglob("answers.jsonl"), None)
    return {"status": final, "answers": str(answers) if answers else None, "kernel": kernel_slug}
