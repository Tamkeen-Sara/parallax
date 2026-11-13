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
import logging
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

log = logging.getLogger("parallax.kaggle_batch")
SCRIPT_FILE = "run_batch.py"


def export_batch(specs: Iterable[LabelTaskSpec], records: list[dict[str, Any]], out_dir: str | Path,
                 images: Optional[Callable[[dict[str, Any]], list[Any]]] = None, prompt_dir: str | Path = "configs/annotation/prompts",
                 extra_fields: Optional[Callable[[dict[str, Any], list[str]], dict[str, Any]]] = None,
                 extra_prompts: Iterable[str] = ()) -> dict[str, Any]:
    """Write a batch folder. Every record must be public; images are saved as JPEG files.

    ``extra_fields`` may add keys to a record's row from the record and the names of its saved
    images (the chunk captioner uses it for ``chunk_plan``). ``extra_prompts`` are prompt files
    copied for steps that are not in a task spec, such as the chunk captioner.
    """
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
    for name in extra_prompts:
        shutil.copy(Path(prompt_dir) / name, out / "prompts" / name)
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
        rows.append({**r, "batch_images": files, **(extra_fields(r, files) if extra_fields else {})})
    write_jsonl(out / "records.jsonl", rows)
    manifest = {"tasks": [s.name for s in specs], "records": len(rows), "images": n_images,
                "data_class": "public", "created_at": time.time()}
    write_json(out / "batch.json", manifest)
    return {**manifest, "dir": str(out)}


def _safe_run(model: Any, step: Any, view: Any, r: dict[str, Any], labels: list[str], role: str, imgs: list[Any], task: str) -> dict[str, Any]:
    """One model call. A failure on one item (for example GPU memory) becomes an unsure answer that says so, not a crashed batch."""
    try:
        return model.run(step, view, r, labels, role, imgs, task)
    except Exception as exc:  # noqa: BLE001  (logged, counted, and written into the answer)
        log.error("model_error task=%s record=%s role=%s error=%s", task, r["record_id"], role, str(exc)[:200])
        key = "verdict" if role == "judge" else "label"
        return {key: "unsure", "reason": f"model error: {type(exc).__name__}", "confidence": 0.0, "model_error": True}


def spread(items: list[Any], n: Optional[int]) -> list[Any]:
    """At most ``n`` items chosen evenly through the list, in order. ``None`` keeps them all."""
    if not n or len(items) <= n:
        return items
    return [items[int((i + 0.5) * len(items) / n)] for i in range(n)]


def answer_batch(batch_dir: str | Path, out_path: str | Path, device: str = "cuda",
                 backend: Optional[Any] = None, records: Optional[list[dict[str, Any]]] = None,
                 resume_paths: Iterable[str | Path] = ()) -> dict[str, int]:
    """Run each task's model proposer and model judge over the batch and write recorded answers.

    This is the function the Kaggle kernel calls. Rule proposals are computed here only so a model judge
    has a proposal to judge; the engine recomputes them locally when the answers are imported.

    The run is resumable. Every answer is appended to ``out_path`` as soon as it exists, and an
    answer already in ``out_path`` or in an earlier partial file in ``resume_paths`` is not
    computed again, so a run that died can be started again with its partial answers. A step may
    set ``params.max_images`` to show the model only that many of the record's images, chosen
    evenly. ``records`` replaces ``records.jsonl`` (used when chunk captions have been attached).
    """
    d = Path(batch_dir)
    out = Path(out_path)
    specs = [load_spec(p) for p in sorted((d / "tasks").glob("*.yaml"))]
    rows = records if records is not None else read_jsonl(d / "records.jsonl")
    model = backend or TransformersBackend(device)
    counts = {"proposer": 0, "judge": 0, "refused": 0, "skipped_done": 0}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.touch()
    answers: dict[tuple[str, str, str], dict[str, Any]] = {}
    for p in [out, *map(Path, resume_paths)]:
        if not Path(p).exists():
            continue
        for a in read_jsonl(p):
            key = (a["task"], a["record_id"], a["role"])
            if key not in answers:
                answers[key] = a["output"]
                if Path(p).resolve() != out.resolve():
                    with out.open("a", encoding="utf-8") as f:
                        f.write(json.dumps(a, sort_keys=True, default=str) + "\n")
    total = len(rows) * len(specs)
    step_no = 0
    t0 = time.time()

    def emit(task: str, record_id: str, role: str, output: dict[str, Any]) -> None:
        with out.open("a", encoding="utf-8") as f:
            f.write(json.dumps({"task": task, "record_id": record_id, "role": role, "output": output}, sort_keys=True, default=str) + "\n")
        answers[(task, record_id, role)] = output
        counts[role] += 1

    for spec in specs:
        for step in (spec.proposer, spec.judge):
            if step and step.prompt:
                step.prompt = str(d / "prompts" / Path(step.prompt).name)
        labels = spec.label_space if spec.label_type != "description" else []
        usable = []
        for r in rows:
            try:
                check_location(r)
                if r.get("data_class") != "public":
                    raise CampusDataRefused(f"record {r['record_id']} is not public")
            except CampusDataRefused:
                counts["refused"] += 1
                continue
            usable.append(r)
        # Two passes, so only one model is on the GPU at a time: every proposal first, then every judgement.
        proposals: dict[str, dict[str, Any]] = {}
        for r in usable:
            step_no += 1
            if step_no == 1 or step_no % 10 == 0:
                log.info("answer_progress task=%s pass=proposer item=%d elapsed_s=%.0f counts=%s", spec.name, step_no,
                         time.time() - t0, json.dumps(counts))
            view = view_of(r, spec.requires)
            key = (spec.name, r["record_id"], "proposer")
            if spec.proposer.backend in ("transformers", "openai_compatible"):
                if key in answers:
                    counts["skipped_done"] += 1
                else:
                    imgs = spread([cv2.imread(str(d / f)) for f in r.get("batch_images") or []], spec.proposer.params.get("max_images"))
                    emit(spec.name, r["record_id"], "proposer",
                         _safe_run(model, spec.proposer, view, r, labels + (["unsure"] if labels else []), "proposer", imgs, spec.name))
                proposals[r["record_id"]] = answers[key]
            elif spec.proposer.backend == "rule":
                # A rule proposal is recomputed locally on import; here it only gives the model judge something to judge.
                proposals[r["record_id"]] = RuleBackend().run(spec.proposer, view, r, labels + (["unsure"] if labels else []), "proposer", None, spec.name)
        if spec.judge is None or spec.judge.backend not in ("transformers", "openai_compatible"):
            continue
        for r in usable:
            step_no += 1
            if step_no % 10 == 0:
                log.info("answer_progress task=%s pass=judge item=%d elapsed_s=%.0f counts=%s", spec.name, step_no,
                         time.time() - t0, json.dumps(counts))
            if (spec.name, r["record_id"], "judge") in answers:
                counts["skipped_done"] += 1
                continue
            proposal = proposals.get(r["record_id"])
            if not proposal:
                continue
            view = view_of(r, spec.requires)
            jimgs = spread([cv2.imread(str(d / f)) for f in r.get("batch_images") or []], spec.judge.params.get("max_images"))
            if independent_mode(spec):
                # The judge answers the task question without seeing the proposal; the engine compares.
                verdict = _safe_run(model, spec.judge, view, r, [*spec.label_space, "unsure"], "proposer", jimgs, spec.name)
            else:
                jview = {**view, "proposal.label": proposal["label"], "proposal.reason": proposal.get("reason", "")}
                verdict = _safe_run(model, spec.judge, jview, r, list(VERDICTS), "judge", jimgs, spec.name)
            emit(spec.name, r["record_id"], "judge", verdict)
    log.info("answer_done %s elapsed_s=%.0f", json.dumps(counts), time.time() - t0)
    return counts


def run_batch_dir(batch_dir: str | Path, work_dir: str | Path, device: str = "cuda", backend: Optional[Any] = None) -> dict[str, Any]:
    """What the Kaggle kernel runs: chunk captions first (when the batch has pieces to caption), then answers.

    Partial outputs of an earlier run may be placed in ``<batch>/resume/`` (``chunks.jsonl`` and
    ``answers.jsonl``) and are continued, not repeated. When captions exist they are attached to
    the records before the task steps run, so every answer is keyed by the id of the record with
    its chunks; the same attachment on the workstation gives the same ids.
    """
    from parallax.pipelines.annotation.chunks import (CAPTION_PROMPT, TransformersCaptioner, attach_all, caption_batch,
                                                      prompt_version)

    d, w = Path(batch_dir), Path(work_dir)
    w.mkdir(parents=True, exist_ok=True)
    model = backend or TransformersBackend(device)
    rows = read_jsonl(d / "records.jsonl")
    resume = d / "resume"
    result: dict[str, Any] = {}
    if any(r.get("chunk_plan") for r in rows):
        manifest = json.loads((d / "batch.json").read_text())
        prompt = d / "prompts" / CAPTION_PROMPT
        captioner = TransformersCaptioner(model, manifest.get("caption_model", "Qwen/Qwen3-VL-4B-Instruct"), prompt)
        result["chunks"] = caption_batch(d, w / "chunks.jsonl", captioner, prompt_version(prompt), [resume / "chunks.jsonl"])
        rows = [{**new, "batch_images": r.get("batch_images"), "chunk_plan": r.get("chunk_plan")}
                for r, new in zip(rows, attach_all(rows, w / "chunks.jsonl"))]
    result["answers"] = answer_batch(d, w / "answers.jsonl", backend=model, records=rows, resume_paths=[resume / "answers.jsonl"])
    return result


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
import logging, traceback
# The kernel log is only available after a run ends, and is empty when a run dies, so the same
# lines and any traceback are also written to files in the output folder.
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s",
                    handlers=[logging.StreamHandler(sys.stdout), logging.FileHandler("/kaggle/working/run.log")])
from parallax.pipelines.annotation.kaggle_batch import run_batch_dir
for b in glob.glob("/kaggle/input/**/BUILD.json", recursive=True)[:1]:
    print(open(b).read())
try:
    counts = run_batch_dir(batches[0], "/kaggle/working")
except BaseException:
    open("/kaggle/working/error.txt", "w").write(traceback.format_exc())
    raise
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
               cli: Optional[Any] = None, publish: bool = True, wait_seconds: float = 6 * 3600, settle_seconds: float = 90.0,
               push_retries: int = 24, push_wait_seconds: float = 300.0) -> dict[str, Any]:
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
    # The Kaggle CLI exits with success when a push is refused (for example when two GPU sessions
    # are already running), so the message is checked and the push retried until a slot is free.
    for attempt in range(push_retries + 1):
        pushed = str(cli.run("kernels", "push", "-p", str(folder)) or "")
        if "push error" not in pushed.lower():
            break
        log.warning("kernel_push_refused attempt=%d message=%s", attempt + 1, pushed.strip()[:200])
        if attempt == push_retries:
            raise RuntimeError(f"Kaggle refused the kernel push {push_retries + 1} times: {pushed.strip()[:200]}")
        time.sleep(push_wait_seconds)
    # Kaggle keeps reporting the previous run's status for a short while after a push, so a failed
    # earlier run would end the wait at once. Give the new version time to be queued first.
    time.sleep(settle_seconds)
    final = wait(kernel_slug, cli=cli, timeout=wait_seconds)
    got = download(kernel_slug, Path(out_dir) / "output", cli=cli)
    answers = next(Path(got).rglob("answers.jsonl"), None)
    return {"status": final, "answers": str(answers) if answers else None, "kernel": kernel_slug}
