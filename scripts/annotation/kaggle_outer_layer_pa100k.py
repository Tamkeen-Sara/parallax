"""Measure the outer layer attribute task against PA-100K's long coat label, models run on Kaggle.

``attribute_outer_layer`` asks Qwen3-VL-4B which outer garment a person wears (none, jacket,
coat, shawl, dupatta, chador, abaya, other), and InternVL3.5 checks the answer. RSTPReid has no
gold for this, but PA-100K labels ``LongCoat`` on every image, which is partial gold: a person
with ``LongCoat`` wears a long outer garment, and a person without it does not wear a long coat
(a short jacket is still possible). So the measurement is:

* on long coat images, the share proposed as a long garment (coat, abaya or chador), as ``none``,
  or as unsure;
* on images without a long coat, the share wrongly proposed as a long garment;
* the second model's false accept rate where gold decides: accepting ``none`` on a long coat
  image, or accepting a long garment on an image without one.

The sample is balanced, half long coat images and half without, from the PA-100K test split.
PA-100K is public research data; no campus data is involved. ``--answers DIR`` skips Kaggle.

    python scripts/annotation/kaggle_outer_layer_pa100k.py
"""

from __future__ import annotations

import argparse
import json
import logging
import random
import sys
import time
from collections import Counter
from pathlib import Path

import cv2
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from parallax.core.config import Settings, StoreConfig  # noqa: E402
from parallax.core.context import Context  # noqa: E402
from parallax.pipelines.annotation.anomaly_eval import wilson  # noqa: E402
from parallax.pipelines.annotation.backends import RecordedBackend  # noqa: E402
from parallax.pipelines.annotation.engine import run_task  # noqa: E402
from parallax.pipelines.annotation.event_record import build_record, scene_summary  # noqa: E402
from parallax.pipelines.annotation.kaggle_batch import export_batch, run_remote  # noqa: E402
from parallax.pipelines.annotation.spec import load_spec  # noqa: E402

log = logging.getLogger("parallax.outer_layer_pa100k")
PROMPTS = ROOT / "configs/annotation/prompts"
TASK = "attribute_outer_layer"
LONG = {"coat", "abaya", "chador"}
UPSCALE = 2  # PA-100K crops are small; the vision language model reads them better enlarged


def rate(k: int, n: int) -> dict:
    return {"k": k, "n": n, "rate": (k / n) if n else None, "ci95": wilson(k, n)}


def score(rows: list[tuple[str, str, bool]]) -> dict:
    """``rows`` holds (proposed label, second model verdict, long coat in gold) per image."""
    pos = [(p, v) for p, v, g in rows if g]
    neg = [(p, v) for p, v, g in rows if not g]
    return {
        "long_coat_images": len(pos),
        "other_images": len(neg),
        "long_coat_proposed_long_garment": rate(sum(p in LONG for p, _ in pos), len(pos)),
        "long_coat_proposed_none": rate(sum(p == "none" for p, _ in pos), len(pos)),
        "long_coat_proposed_unsure": rate(sum(p == "unsure" for p, _ in pos), len(pos)),
        "other_proposed_long_garment": rate(sum(p in LONG for p, _ in neg), len(neg)),
        "other_proposed_unsure": rate(sum(p == "unsure" for p, _ in neg), len(neg)),
        "second_model_false_accept": rate(
            sum(v == "accept" for p, v in pos if p == "none") + sum(v == "accept" for p, v in neg if p in LONG),
            sum(p == "none" for p, _ in pos) + sum(p in LONG for p, _ in neg)),
        "second_model_true_accept": rate(sum(v == "accept" for p, v in pos if p in LONG), sum(p in LONG for p, _ in pos)),
    }


def sample(ann_path: Path, n_each: int, seed: int) -> list[tuple[str, bool]]:
    """A balanced sample of test images: (file name, long coat in gold)."""
    from scipy.io import loadmat

    ann = loadmat(str(ann_path))
    names = [str(a[0][0]) for a in ann["attributes"]]
    files = [str(f[0][0]) for f in ann["test_images_name"]]
    y = ann["test_label"][:, names.index("LongCoat")] == 1
    rng = random.Random(seed)
    pos = [f for f, g in zip(files, y) if g]
    neg = [f for f, g in zip(files, y) if not g]
    rng.shuffle(pos)
    rng.shuffle(neg)
    return [(f, True) for f in pos[:n_each]] + [(f, False) for f in neg[:n_each]]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--work", type=Path, default=ROOT / "runs/annotation/outer_layer_pa100k")
    ap.add_argument("--data", type=Path, default=ROOT / "data/pa100k/PA-100K")
    ap.add_argument("--per-class", type=int, default=100)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--answers", type=Path, default=None)
    ap.add_argument("--batch-slug", default="tamkeensara/parallax-vlm-outer-batch")
    ap.add_argument("--code-slug", default="tamkeensara/parallax-code-vlm")
    ap.add_argument("--kernel-slug", default="tamkeensara/parallax-vlm-outer")
    ap.add_argument("--out", type=Path, default=ROOT / "results/annotation_engine.json")
    ap.add_argument("--no-write", action="store_true")
    args = ap.parse_args(argv)
    args.work.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s",
                        handlers=[logging.StreamHandler(sys.stdout), logging.FileHandler(args.work / "run.log", encoding="utf-8")])
    chosen = sample(args.data / "annotation.mat", args.per_class, args.seed)
    raw = yaml.safe_load((ROOT / f"configs/annotation/tasks/{TASK}.yaml").read_text())
    raw["judge"]["rules"] = []  # a still image has one box, so the track geometry rule does not apply
    raw["proposer"]["params"] = {**raw["proposer"].get("params", {}), "max_images": 1, "max_tokens": 120}
    raw["judge"]["model"]["params"] = {"max_images": 1, "max_tokens": 150}
    spec_path = args.work / "specs" / f"{TASK}.yaml"
    spec_path.parent.mkdir(parents=True, exist_ok=True)
    spec_path.write_text(yaml.safe_dump(raw, sort_keys=False))
    spec = load_spec(spec_path)
    records, gold, paths = [], {}, {}
    for name, g in chosen:
        img = cv2.imread(str(args.data / "data" / name))
        tid = f"pa100k:{Path(name).stem}:0"  # the camera:local_track:start_frame form a label source needs
        track = {"tracklet_id": tid, "camera_id": "pa100k", "start_s": 0.0, "end_s": 0.0, "duration_s": 0.0, "n_boxes": 1,
                 "mean_box_h": float(img.shape[0] * UPSCALE), "median_speed_px_s": None, "path_len_px": None,
                 "displacement_px": None, "attributes": {}, "pose": None}
        rec = build_record("tracklet", [{"tracklet_id": tid, "start_s": 0.0, "end_s": 0.0}],
                           scene_summary("pa100k", "pa100k", None), [track], "public", "pa100k")
        records.append(rec)
        gold[rec["record_id"]] = g
        paths[rec["record_id"]] = args.data / "data" / name
    log.info("records n=%d long_coat=%d", len(records), sum(gold.values()))

    def provider(rec):
        img = cv2.imread(str(paths[rec["record_id"]]))
        return [cv2.resize(img, None, fx=UPSCALE, fy=UPSCALE, interpolation=cv2.INTER_CUBIC)]

    answers_dir = args.answers
    if answers_dir is None:
        batch = export_batch([spec], records, args.work / "batch", images=provider, prompt_dir=PROMPTS)
        log.info("exported records=%d images=%d", batch["records"], batch["images"])
        res = run_remote(batch["dir"], args.batch_slug, args.code_slug, args.kernel_slug, args.work / "kaggle")
        log.info("kaggle_result %s", json.dumps(res))
        if not res.get("answers"):
            log.error("the Kaggle run produced no answers.jsonl; see %s", args.work / "kaggle")
            return 1
        answers_dir = Path(res["answers"]).parent

    rec_backend = RecordedBackend.from_jsonl(answers_dir / "answers.jsonl")
    db = args.work / "store.db"
    if db.exists():
        db.unlink()
    ctx = Context.from_settings(Settings(site="public", data_class="public", store=StoreConfig(
        url=f"sqlite:///{db.as_posix()}", evidence_dir=str(args.work / "evidence"), eventlog_path=str(args.work / "eventlog.jsonl"),
        artifacts_dir=str(ROOT / "artifacts"))))
    got = run_task(ctx, spec, records, backends={"proposer": rec_backend, "judge": rec_backend})
    log.info("engine_run counts=%s", json.dumps(got["counts"]))
    rows = []
    for r in records:
        p = ctx.store.get("proposal", f"p-{TASK}:{r['record_id']}")
        j = ctx.store.get("judgement", f"j-{TASK}:{r['record_id']}")
        rows.append((p["label"], j["verdict"] if j else "none", gold[r["record_id"]]))
    table = {
        "dataset": f"PA-100K test split (public), {args.per_class} long coat images and {args.per_class} without, seed {args.seed}",
        "gold": "PA-100K LongCoat, partial: it says whether a long outer garment is worn, not which one, and a short jacket counts as no long coat",
        "long_garment_labels": sorted(LONG),
        "label_distribution": {
            "long_coat": dict(sorted(Counter(p for p, _, g in rows if g).items())),
            "other": dict(sorted(Counter(p for p, _, g in rows if not g).items())),
        },
        **score(rows),
        "setup": {"measured_at": time.strftime("%Y-%m-%d %H:%M:%S"), "proposer_model": "Qwen/Qwen3-VL-4B-Instruct",
                  "second_model": "OpenGVLab/InternVL3_5-4B-HF", "images_upscaled": UPSCALE},
    }
    print(json.dumps(table, indent=1, default=str))
    (args.work / "table.json").write_text(json.dumps(table, indent=1, default=str))
    if not args.no_write:
        data = json.loads(args.out.read_text()) if args.out.exists() else {}
        data.setdefault("tasks", {})["attribute_outer_layer_pa100k"] = table
        args.out.write_text(json.dumps(data, indent=1, sort_keys=True, default=str))
        log.info("results_written %s", args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
