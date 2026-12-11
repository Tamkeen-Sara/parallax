"""Measure the attribute and description tasks on public RSTPReid person images, models run on Kaggle.

* ``search_description``: Qwen3-VL-4B writes one sentence per image. It is compared with the two
  captions people wrote for that image in RSTPReid with a rough text measure
  (``parallax/pipelines/annotation/text_measure.py``): word F1, colour F1 and garment F1, with a
  baseline that scores the same sentences against the captions of a different person. This is a
  proxy for description quality, not an accuracy.
* ``attribute_outer_layer`` and ``attribute_coverage_level``: no public dataset holds gold for
  these (Market-1501 has no attribute file here, RSTPReid has captions but no labels, and no
  public data labels full concealment). Nothing is derived as gold. The run measures output
  format and failure modes: valid class rate, unsure rate, parse failures, class distribution,
  and how often the second model (InternVL3.5) accepts the first one's value.

Same structure as ``kaggle_anomaly_public.py``: logged, resumable, and ``--answers DIR`` skips Kaggle.
"""

from __future__ import annotations

import argparse
import json
import logging
import random
import re
import shutil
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
from parallax.pipelines.annotation.study import items_of  # noqa: E402
from parallax.pipelines.annotation.text_measure import compare, forbidden_terms  # noqa: E402

log = logging.getLogger("parallax.attributes_public")
PROMPTS = ROOT / "configs/annotation/prompts"
UPSCALE = 3  # RSTPReid crops are about 67 by 143 pixels, too small for a vision language model as they are
TASKS = ("search_description", "attribute_outer_layer", "attribute_coverage_level")


def write_specs(work: Path) -> dict[str, Path]:
    """Measurement copies of the specs. Still images have one box, so the track geometry rule is dropped."""
    out = {}
    for name in TASKS:
        raw = yaml.safe_load((ROOT / f"configs/annotation/tasks/{name}.yaml").read_text())
        raw["judge"]["rules"] = []
        raw["proposer"]["params"] = {**raw["proposer"].get("params", {}), "max_images": 1, "max_tokens": 120}
        if "model" in raw["judge"]:
            raw["judge"]["model"]["params"] = {"max_images": 1, "max_tokens": 150}
        p = work / "specs" / f"{name}.yaml"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(yaml.safe_dump(raw, sort_keys=False))
        out[name] = p
    return out


def build_records(data: Path, n: int, seed: int) -> tuple[list[dict], dict[str, list[str]], dict[str, Path]]:
    by_image: dict[str, list[str]] = {}
    for line in (data / "rstpreid/test_queries.jsonl").read_text(encoding="utf-8").splitlines():
        q = json.loads(line)
        by_image.setdefault(q["image_id"], []).append(q["query"])
    ids = sorted(by_image)
    random.Random(seed).shuffle(ids)
    records, captions, paths = [], {}, {}
    for image_id in ids[:n]:
        path = data / "rstpreid/imgs" / image_id
        img = cv2.imread(str(path))
        cam = re.search(r"_c(\d+)_", image_id)
        camera = f"rstpreid_c{cam.group(1) if cam else 0}"
        tid = f"{camera}:{Path(image_id).stem}:0"  # the camera:local_track:start_frame form a label source needs
        track = {"tracklet_id": tid, "camera_id": camera, "start_s": 0.0, "end_s": 0.0,
                 "duration_s": 0.0, "n_boxes": 1, "mean_box_h": float(img.shape[0] * UPSCALE), "median_speed_px_s": None,
                 "path_len_px": None, "displacement_px": None, "attributes": {}, "pose": None}
        rec = build_record("tracklet", [{"tracklet_id": tid, "start_s": 0.0, "end_s": 0.0}],
                           scene_summary(track["camera_id"], "rstpreid", None), [track], "public", "rstpreid")
        records.append(rec)
        captions[rec["record_id"]] = by_image[image_id]
        paths[rec["record_id"]] = path
    return records, captions, paths


def attribute_table(ctx, name: str) -> dict:
    rows = []
    for item in items_of(ctx, name):
        p = ctx.store.get("proposal", f"p-{item['item_id']}")
        j = ctx.store.get("judgement", f"j-{item['item_id']}")
        rows.append((p, j))
    n = len(rows)
    spec = load_spec(ROOT / f"configs/annotation/tasks/{name}.yaml")
    space = set(spec.label_space)
    parse_fail = sum(p["reason"].startswith("the reply named none of") for p, _ in rows)
    committed = [p for p, _ in rows if p["label"] != "unsure"]
    verdicts = Counter(j["verdict"] for _, j in rows)

    def rate(k, d):
        return {"k": k, "n": d, "rate": (k / d) if d else None, "ci95": wilson(k, d)}

    return {
        "task": name, "items": n, "gold": "none (no public ground truth exists for this attribute; nothing was derived)",
        "label_distribution": dict(sorted(Counter(p["label"] for p, _ in rows).items())),
        "valid_class_rate": rate(sum(p["label"] in space or p["label"] == "unsure" for p, _ in rows), n),
        "parse_failure_rate": rate(parse_fail, n),
        "unsure_rate": rate(sum(p["label"] == "unsure" for p, _ in rows), n),
        "mean_confidence_committed": (sum(p["confidence"] for p in committed) / len(committed)) if committed else None,
        "second_model_verdicts": dict(sorted(verdicts.items())),
        "second_model_accept_rate_of_committed": rate(sum(j["verdict"] == "accept" for p, j in rows if p["label"] != "unsure"), len(committed)),
        "note": "inter-model agreement and output format only; neither is accuracy",
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--work", type=Path, default=ROOT / "runs/annotation/attributes_public")
    ap.add_argument("--data", type=Path, default=Path("D:/parallax/parallax/data"))
    ap.add_argument("--images", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--answers", type=Path, default=None)
    ap.add_argument("--batch-slug", default="tamkeensara/parallax-vlm-attr-batch")
    ap.add_argument("--code-slug", default="tamkeensara/parallax-code-vlm")
    ap.add_argument("--kernel-slug", default="tamkeensara/parallax-vlm-attr")
    ap.add_argument("--out", type=Path, default=ROOT / "results/annotation_engine.json")
    ap.add_argument("--no-write", action="store_true")
    args = ap.parse_args(argv)
    args.work.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s",
                        handlers=[logging.StreamHandler(sys.stdout), logging.FileHandler(args.work / "run.log", encoding="utf-8")])
    records, captions, paths = build_records(args.data, args.images, args.seed)
    specs = {k: load_spec(v) for k, v in write_specs(args.work).items()}
    log.info("records n=%d", len(records))

    def provider(rec):
        img = cv2.imread(str(paths[rec["record_id"]]))
        return [cv2.resize(img, None, fx=UPSCALE, fy=UPSCALE, interpolation=cv2.INTER_CUBIC)]

    answers_dir = args.answers
    if answers_dir is None:
        batch = export_batch(specs.values(), records, args.work / "batch", images=provider, prompt_dir=PROMPTS)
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

    rec = RecordedBackend.from_jsonl(answers_dir / "answers.jsonl")
    db = args.work / "store.db"
    if db.exists():
        db.unlink()
    ctx = Context.from_settings(Settings(site="public", data_class="public", store=StoreConfig(
        url=f"sqlite:///{db.as_posix()}", evidence_dir=str(args.work / "evidence"), eventlog_path=str(args.work / "eventlog.jsonl"),
        artifacts_dir=str(ROOT / "artifacts"))))
    for name, spec in specs.items():
        got = run_task(ctx, spec, records, backends={"proposer": rec, "judge": rec})
        log.info("engine_run task=%s counts=%s", name, json.dumps(got["counts"]))

    props = [ctx.store.get("proposal", f"p-search_description:{r['record_id']}") for r in records]
    pairs = [(p["label"], captions[r["record_id"]]) for p, r in zip(props, records) if p["label"] != "unsure"]
    texts = [t for t, _ in pairs]
    all_caps = [c for r in records for c in captions[r["record_id"]]]
    table = {
        "search_description": {
            "dataset": "RSTPReid test split (public), images sampled with seed %d" % args.seed, "images": len(records),
            "descriptions_written": len(pairs), "empty_or_unsure": len(records) - len(pairs),
            "model": "Qwen/Qwen3-VL-4B-Instruct", "reference": "the two human captions per image in RSTPReid",
            "text_measure": compare(pairs, seed=args.seed),
            "mean_words": (sum(len(t.split()) for t in texts) / len(texts)) if texts else None,
            "with_forbidden_terms": sum(bool(forbidden_terms(t)) for t in texts),
            "reference_captions_mean_words": sum(len(c.split()) for c in all_caps) / len(all_caps),
            "caveat": "word, colour and garment overlap with human captions is a rough proxy for description quality, not accuracy; "
                      "the descriptions are always reviewed by a person",
            "example": {"description": texts[0] if texts else None, "captions": pairs[0][1] if pairs else None},
        },
        "attribute_outer_layer": attribute_table(ctx, "attribute_outer_layer"),
        "attribute_coverage_level": attribute_table(ctx, "attribute_coverage_level"),
    }
    all_queries = [json.loads(x)["query"] for x in (args.data / "rstpreid/test_queries.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
    table["attribute_coverage_level"]["public_gold_search"] = {
        "market1501_attribute_file": "not present in data/market1501",
        "rstpreid_captions_checked": len(all_queries),
        "captions_mentioning_hijab_veil_abaya_or_chador": sum(bool(re.search(r"hijab|veil|burka|niqab|abaya|chador", q.lower())) for q in all_queries),
        "note": "the dataset has no concealment labels, so coverage_level was only run to check output format and failure modes",
    }
    meta = {"measured_at": time.strftime("%Y-%m-%d %H:%M:%S"), "proposer_model": "Qwen/Qwen3-VL-4B-Instruct",
            "second_model": "OpenGVLab/InternVL3_5-4B-HF", "images_upscaled": UPSCALE}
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
