"""Run the Grounded SAM 2 annotator on a Kaggle GPU for one public clip.

Uses the same plumbing as the training and annotation batches (``parallax.pipelines.training.kaggle``):
the code wheel is published as a private dataset, the clip goes up as a second private dataset, a
script kernel runs ``scripts/kaggle_gsam2_kernel.py`` on a GPU, and the MOT rows and a run report are
downloaded. Only public clips may be sent. The caller must say so with ``data_class="public"``, and
the kernel checks the same flag again on its side.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any, Optional

import cv2

KERNEL_SOURCE = Path(__file__).resolve().parents[3] / "scripts" / "kaggle_gsam2_kernel.py"


class PublicDataOnly(RuntimeError):
    pass


def write_clip_dataset(clip: str | Path, out_dir: str | Path, dataset_slug: str, clip_id: str, data_source: str,
                       data_class: str, prompts: str = "person.", max_frames: int = 150, chunk: int = 30) -> Path:
    """Copy the first ``max_frames`` frames of a public clip into an upload folder next to ``run.json``."""
    if data_class != "public":
        raise PublicDataOnly("only a clip from a public dataset (data_class public) may be uploaded to Kaggle; campus footage never leaves the lab")
    out = Path(out_dir)
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    cap = cv2.VideoCapture(str(clip))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    writer, n = None, 0
    while n < max_frames:
        ok, img = cap.read()
        if not ok:
            break
        if writer is None:
            writer = cv2.VideoWriter(str(out / "clip.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), fps, (img.shape[1], img.shape[0]))
        writer.write(img)
        n += 1
    cap.release()
    if writer is None:
        raise RuntimeError(f"could not read any frame from {clip}")
    writer.release()
    (out / "run.json").write_text(json.dumps({"data_class": "public", "data_source": data_source, "clip_id": clip_id, "prompts": prompts,
                                              "max_frames": n, "chunk": chunk}, indent=2))
    (out / "dataset-metadata.json").write_text(json.dumps({"title": dataset_slug.split("/", 1)[1], "id": dataset_slug, "licenses": [{"name": "other"}]}))
    return out


def kernel_folder(kernel_slug: str, clip_slug: str, code_slug: str, out_dir: str | Path) -> Path:
    from parallax.pipelines.training.kaggle import check_slug

    check_slug(kernel_slug)
    out = Path(out_dir)
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    shutil.copy(KERNEL_SOURCE, out / "run_gsam2.py")
    meta = {"id": kernel_slug, "title": kernel_slug.split("/", 1)[1], "code_file": "run_gsam2.py", "language": "python", "kernel_type": "script",
            "is_private": True, "enable_gpu": True, "enable_tpu": False, "enable_internet": True,
            "dataset_sources": [clip_slug, code_slug], "competition_sources": [], "kernel_sources": [], "model_sources": []}
    (out / "kernel-metadata.json").write_text(json.dumps(meta, indent=2))
    return out


def run_remote(clip: str | Path, clip_id: str, data_source: str, data_class: str, clip_slug: str, code_slug: str, kernel_slug: str,
               out_dir: str | Path, prompts: str = "person.", max_frames: int = 150, chunk: int = 30, cli: Optional[Any] = None,
               publish: bool = True, wait_seconds: float = 3 * 3600) -> dict[str, Any]:
    from parallax.pipelines.training.kaggle import KaggleCLI, KaggleError, download, publish_code, wait

    cli = cli or KaggleCLI()
    out = Path(out_dir)
    folder = write_clip_dataset(clip, out / "dataset", clip_slug, clip_id, data_source, data_class, prompts, max_frames, chunk)
    if publish:
        publish_code(code_slug, cli=cli)
    try:
        cli.run("datasets", "status", clip_slug)
        cli.run("datasets", "version", "-p", str(folder), "-m", f"clip {clip_id}", "--dir-mode", "zip")
    except KaggleError:
        cli.run("datasets", "create", "-p", str(folder), "--dir-mode", "zip")
    kernel = kernel_folder(kernel_slug, clip_slug, code_slug, out / "kernel")
    cli.run("kernels", "push", "-p", str(kernel))
    try:
        final = wait(kernel_slug, poll_seconds=30.0, cli=cli, timeout=wait_seconds)
    finally:
        got = download(kernel_slug, out / "output", cli=cli)
    report = next(Path(got).rglob("report.json"), None)
    mot = next(Path(got).rglob(f"{clip_id}.txt"), None)
    return {"status": final, "report": json.loads(report.read_text()) if report else None, "mot": str(mot) if mot else None, "kernel": kernel_slug}
