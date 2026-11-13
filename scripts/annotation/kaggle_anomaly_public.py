"""Measure the Module 1 anomaly tasks on public data: CUHK Avenue and Le2i falls, models run on Kaggle.

Steps, each logged to ``<work>/run.log`` and each safe to run again:

1. Cut the videos into clips and build Event Records with CPU motion tracks and gold labels
   (``parallax/pipelines/annotation/public_clips.py``). Videos are only read.
2. Export one public batch: sampled frames per 5 second piece of each clip, the task specs, the
   prompts. ``event_anomaly`` (rule proposer) gets a model judge here so its judge can be
   measured too; the shipped spec only has rule checks.
3. Run it on a Kaggle GPU: Qwen3-VL-4B writes the chunk captions, then proposes for
   ``event_anomaly_vlm``; InternVL3.5-4B judges both tasks. The run is resumable: partial
   ``chunks.jsonl`` and ``answers.jsonl`` placed in ``<work>/resume`` are continued.
4. Import the answers through the engine with the recorded backend and measure against gold.
   The table goes into results/annotation_engine.json under ``tasks``.

Anomaly labels are never auto accepted. Pass ``--answers DIR`` (a folder holding ``answers.jsonl``
and ``chunks.jsonl`` from an earlier Kaggle run) to skip Kaggle, and ``--limit-videos N`` for a
small smoke run.
"""

from __future__ import annotations

import argparse
import json
import logging
import shutil
import sys
import time
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from parallax.core.config import Settings, StoreConfig  # noqa: E402
from parallax.core.context import Context  # noqa: E402
from parallax.pipelines.annotation.anomaly_eval import measure_anomaly  # noqa: E402
from parallax.pipelines.annotation.backends import RecordedBackend, RuleBackend  # noqa: E402
from parallax.pipelines.annotation.chunks import ChunkSampler, attach_all  # noqa: E402
from parallax.pipelines.annotation.engine import run_task  # noqa: E402
from parallax.pipelines.annotation.kaggle_batch import export_batch, run_remote  # noqa: E402
from parallax.pipelines.annotation.public_clips import avenue_clips, le2i_clips  # noqa: E402
from parallax.pipelines.annotation.spec import load_spec  # noqa: E402
from parallax.pipelines.data.common import read_jsonl, write_jsonl  # noqa: E402

log = logging.getLogger("parallax.anomaly_public")
PROMPTS = ROOT / "configs/annotation/prompts"
JUDGE_MODEL = "OpenGVLab/InternVL3_5-4B-HF"
BANNED = ("face", "faces", "angry", "happy", "sad", "emotion", "intent", "ethnic", "religio")


def write_specs(work: Path) -> dict[str, Path]:
    """Measurement copies of the two specs: image limits for the models, and a model judge on the rule task."""
    out = {}
    vlm = yaml.safe_load((ROOT / "configs/annotation/tasks/event_anomaly_vlm.yaml").read_text())
    vlm["proposer"]["params"] = {"max_images": 8, "max_tokens": 200}
    vlm["judge"]["model"]["params"] = {"max_images": 2, "max_tokens": 200}
    rule = yaml.safe_load((ROOT / "configs/annotation/tasks/event_anomaly.yaml").read_text())
    rule["judge"]["model"] = {"backend": "transformers", "model": JUDGE_MODEL, "prompt": "event_anomaly_judge.txt",
                              "params": {"max_images": 2, "max_tokens": 200}}
    rule["requires"] = [*rule["requires"], "chunks"]  # the judge reads the same record view as the model proposer
    for name, raw in (("event_anomaly_vlm", vlm), ("event_anomaly", rule)):
        p = work / "specs" / f"{name}.yaml"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(yaml.safe_dump(raw, sort_keys=False))
        out[name] = p
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--work", type=Path, default=ROOT / "runs/annotation/anomaly_public")
    ap.add_argument("--data", type=Path, default=Path("D:/parallax/parallax/data"))
    ap.add_argument("--limit-videos", type=int, default=None)
    ap.add_argument("--answers", type=Path, default=None)
    ap.add_argument("--batch-slug", default="tamkeensara/parallax-vlm-anomaly-batch")
    ap.add_argument("--code-slug", default="tamkeensara/parallax-code-vlm")
    ap.add_argument("--kernel-slug", default="tamkeensara/parallax-vlm-anomaly")
    ap.add_argument("--out", type=Path, default=ROOT / "results/annotation_engine.json")
    ap.add_argument("--no-write", action="store_true", help="print the table without touching the results file")
    args = ap.parse_args(argv)
    args.work.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s",
                        handlers=[logging.StreamHandler(sys.stdout), logging.FileHandler(args.work / "run.log", encoding="utf-8")])

    cache = args.work / "records.jsonl"
    meta_path = args.work / "gold.json"
    if cache.exists() and meta_path.exists():
        records, gold = read_jsonl(cache), json.loads(meta_path.read_text())
        paths = json.loads((args.work / "paths.json").read_text())
        log.info("records_loaded n=%d from %s", len(records), cache)
    else:
        t0 = time.time()
        a_rec, a_gold, a_meta = avenue_clips(args.data / "avenue", 10.0, args.limit_videos)
        log.info("avenue_clips n=%d left_out=%d elapsed_s=%.0f", len(a_rec), a_meta["left_out_ambiguous_windows"], time.time() - t0)
        l_rec, l_gold, l_meta = le2i_clips(args.data / "le2i", 5.0, args.limit_videos)
        log.info("le2i_clips n=%d left_out=%d elapsed_s=%.0f", len(l_rec), l_meta["left_out_ambiguous_windows"], time.time() - t0)
        records, gold = a_rec + l_rec, {**a_gold, **l_gold}
        paths = {**a_meta["video_paths"], **l_meta["video_paths"]}
        paths["_left_out"] = {"cuhk_avenue": a_meta["left_out_ambiguous_windows"], "le2i_fall": l_meta["left_out_ambiguous_windows"]}
        write_jsonl(cache, records)
        meta_path.write_text(json.dumps(gold))
        (args.work / "paths.json").write_text(json.dumps(paths))
    video_of = {k: v for k, v in paths.items() if k != "_left_out"}
    specs = {k: load_spec(v) for k, v in write_specs(args.work).items()}

    answers_dir = args.answers
    if answers_dir is None:
        sampler = ChunkSampler(lambda ref: video_of[ref["video_id"]], chunk_s=5.0, frames_per_chunk=4)
        batch = export_batch(specs.values(), records, args.work / "batch", images=sampler.images, prompt_dir=PROMPTS,
                             extra_fields=sampler.extra_fields, extra_prompts=["chunk_caption.txt"])
        bj = json.loads((Path(batch["dir"]) / "batch.json").read_text())
        bj["caption_model"] = "Qwen/Qwen3-VL-4B-Instruct"
        (Path(batch["dir"]) / "batch.json").write_text(json.dumps(bj))
        resume = args.work / "resume"
        if resume.exists():
            shutil.copytree(resume, Path(batch["dir"]) / "resume")
        log.info("exported records=%d images=%d", batch["records"], batch["images"])
        res = run_remote(batch["dir"], args.batch_slug, args.code_slug, args.kernel_slug, args.work / "kaggle")
        log.info("kaggle_result %s", json.dumps(res))
        if not res.get("answers"):
            log.error("the Kaggle run produced no answers.jsonl; see %s", args.work / "kaggle")
            return 1
        answers_dir = Path(res["answers"]).parent

    chunks_path = answers_dir / "chunks.jsonl"
    chunked = attach_all(records, chunks_path)
    gold2 = {new["record_id"]: gold[old["record_id"]] for old, new in zip(records, chunked)}
    rec = RecordedBackend.from_jsonl(answers_dir / "answers.jsonl")
    db = args.work / "store.db"
    if db.exists():
        db.unlink()
    ctx = Context.from_settings(Settings(site="public", data_class="public", store=StoreConfig(
        url=f"sqlite:///{db.as_posix()}", evidence_dir=str(args.work / "evidence"), eventlog_path=str(args.work / "eventlog.jsonl"),
        artifacts_dir=str(ROOT / "artifacts"))))
    caps = read_jsonl(chunks_path)
    for name, spec in specs.items():
        proposer = RuleBackend() if spec.proposer.backend == "rule" else rec
        got = run_task(ctx, spec, chunked, backends={"proposer": proposer, "judge": rec})
        log.info("engine_run task=%s counts=%s", name, json.dumps(got["counts"]))

    words = [len(c["text"].split()) for c in caps]
    table = {
        "chunk_captioner": {
            "model": "Qwen/Qwen3-VL-4B-Instruct", "pieces_captioned": len(caps),
            "records_with_chunks": len({c["record_id"] for c in caps}), "empty_captions": sum(not c["text"].strip() for c in caps),
            "mean_words": sum(words) / len(words) if words else None,
            "captions_with_banned_terms": sum(any(b in c["text"].lower() for b in BANNED) for c in caps),
            "note": "format and rule check only; the captions have no gold text, so no accuracy is claimed",
        },
    }
    for name in ("event_anomaly", "event_anomaly_vlm"):
        table[name] = {
            "avenue": measure_anomaly(ctx, name, gold2, "cuhk_avenue"),
            "le2i": measure_anomaly(ctx, name, gold2, "le2i_fall"),
            "le2i_exact_class": measure_anomaly(ctx, name, gold2, "le2i_fall", exact=True),
        }
    left = paths.get("_left_out", {})
    meta = {"clip_seconds": {"cuhk_avenue": 10.0, "le2i_fall": 5.0}, "chunk_seconds": 5.0, "frames_per_chunk": 4,
            "tracks": "CPU motion annotator (background subtraction), not people detection",
            "windows_left_out_as_ambiguous": left, "limit_videos": args.limit_videos,
            "gold": "Avenue frame labels (a window is abnormal with at least 25 abnormal frames, normal with none, otherwise left out); "
                    "Le2i fall frame ranges (fall with at least 8 fall frames, normal with none, otherwise left out)",
            "proposer_models": {"event_anomaly": "rule anomaly_from_motion (running or loitering from speed and dwell)",
                                "event_anomaly_vlm": "Qwen/Qwen3-VL-4B-Instruct"}, "judge_model": JUDGE_MODEL,
            "measured_at": time.strftime("%Y-%m-%d %H:%M:%S")}
    for k in table:
        table[k]["setup"] = meta
    print(json.dumps(table, indent=1, default=str)[:6000])
    (args.work / "table.json").write_text(json.dumps(table, indent=1, default=str))
    if not args.no_write:
        data = json.loads(args.out.read_text()) if args.out.exists() else {}
        data.setdefault("tasks", {}).update(table)
        args.out.write_text(json.dumps(data, indent=1, sort_keys=True, default=str))
        log.info("results_written %s", args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
