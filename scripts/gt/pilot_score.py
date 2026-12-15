"""Pilot scoring of the pipeline against the first two dense ground truth clips (D001 and D006).

For each clip the script runs the campus perception settings (RF-DETR on a 3 by 2 tile grid and
ByteTrack) on every frame of the 5 frames a second clip, which lines up one to one with the CVAT
frames, and then compares with the manual boxes:

* detection: precision and recall at IoU 0.5, recall per visibility level and for the back rows;
* identity within the clip: IDF1, identity switches and fragments of the tracker ids against the
  annotated local ids;
* attributes: agreement of the PA-100K attribute model and of the platform's colour naming with the
  annotated attire, on the attributes both describe;
* a split by derived coverage level (open, partial, full). A level with fewer than five people is
  reported as insufficient, not as a rate.

Derived definitions, which are this script's and not the annotation schema's:

* back row: a person whose median box height is in the smallest third of the clip's people. The
  cameras look from the front of the room, so the back rows are the smallest people.
* coverage level: full when the face covering is full; partial when the head covering is a hijab,
  dupatta, scarf or chador, or the face covering is partial; open otherwise.

Detections are cached in the work folder, so scoring can be rerun without running the detector.
Clips, frames and crops never leave the work folder; the result holds only counts and rates.

    python scripts/gt/pilot_score.py --clips runs/gt/clips --gt "data/Annotated GT" --out runs/gt/pilot
"""

from __future__ import annotations

import argparse
import json
import logging
import pickle
import sys
import time
import zipfile
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Optional

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

log = logging.getLogger("parallax.gt.pilot")
IOU = 0.5
MIN_LEVEL_PEOPLE = 5
PARTIAL_HEAD = {"hijab", "dupatta", "scarf", "chador"}
COLOUR_MAP = {"navy": "blue", "sky blue": "blue", "maroon": "red"}
# PA-100K attribute against the annotated attribute: (annotated field, values that mean yes, values that mean no).
ATTRIBUTE_PAIRS = {
    "Hat": ("head_covering", {"cap"}, {"none"}),
    "Backpack": ("carried_item", {"backpack"}, {"none"}),
    "HandBag": ("carried_item", {"handbag"}, {"none"}),
    "LongCoat": ("outer_layer", {"abaya", "coat", "chador"}, {"none"}),
    "Trousers": ("lower_garment_type", {"trousers", "jeans"}, {"shalwar", "skirt", "shorts"}),
}


# Ground truth


def read_cvat(zip_path: Path) -> dict[str, Any]:
    """Person boxes per frame from a CVAT 1.1 video export: {frame: [(local_id, box, attributes)]} and people."""
    with zipfile.ZipFile(zip_path) as zf:
        x = ET.fromstring(zf.read("annotations.xml"))
    meta = x.find("meta")
    task = meta.find("task") if meta.find("task") is not None else meta.find("job")
    size = task.find("original_size")
    frames: dict[int, list] = defaultdict(list)
    people: dict[str, dict[str, Any]] = {}
    for tr in x.findall("track"):
        if tr.get("label") != "person":
            continue
        pid = f"t{tr.get('id')}"
        attrs_seen: dict[str, Counter] = defaultdict(Counter)
        for b in tr.findall("box"):
            if b.get("outside") == "1":
                continue
            attrs = {a.get("name"): (a.text or "") for a in b.findall("attribute")}
            if attrs.get("local_id"):
                pid = f"l{attrs['local_id']}"
            box = np.array([float(b.get(k)) for k in ("xtl", "ytl", "xbr", "ybr")])
            frames[int(b.get("frame"))].append((pid, box, attrs))
            for k, v in attrs.items():
                attrs_seen[k][v] += 1
        people[pid] = {k: c.most_common(1)[0][0] for k, c in attrs_seen.items()}
    return {"frames": dict(frames), "people": people, "size": (int(size.findtext("width")), int(size.findtext("height"))),
            "n_frames": int(task.findtext("size"))}


def coverage_level(a: dict[str, str]) -> str:
    if a.get("face_covering") == "full":
        return "full"
    if a.get("head_covering") in PARTIAL_HEAD or a.get("face_covering") == "partial":
        return "partial"
    return "open"


# Pipeline


def run_pipeline(clip: Path, site: Path, n_frames: int) -> dict[int, list[tuple[int, np.ndarray, float]]]:
    """Tracker id, box and score of every person the campus perception settings find on each frame."""
    import cv2

    from parallax.core.config import load_settings
    from parallax.perception.pipeline import Perception
    from parallax.perception.video import Frame

    cfg = load_settings(site).perception
    cfg.sample_fps = 5.0
    cfg.pose = "none"
    cfg.cache = None
    perception = Perception(cfg)
    cap = cv2.VideoCapture(str(clip))
    fps = cap.get(cv2.CAP_PROP_FPS) or 5.0
    out: dict[int, list] = {}
    i = 0
    t0 = time.time()
    while i < n_frames:
        ok, img = cap.read()
        if not ok:
            break
        res = perception(Frame("pilot", i, i / fps, img, fps))
        out[i] = [(o.local_track_id, np.array([o.bbox.x1, o.bbox.y1, o.bbox.x2, o.bbox.y2]), o.score) for o in res.persons]
        i += 1
        if i % 10 == 0:
            log.info("%s frame %d of %d, %.1f s a frame", clip.stem, i, n_frames, (time.time() - t0) / i)
    cap.release()
    return out


# Matching and scores


def iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    if not len(a) or not len(b):
        return np.zeros((len(a), len(b)))
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area = lambda r: (r[:, 2] - r[:, 0]) * (r[:, 3] - r[:, 1])
    return inter / (area(a)[:, None] + area(b)[None, :] - inter + 1e-9)


def match_frame(gt: list, pred: list) -> list[tuple[int, int]]:
    """Index pairs (gt, pred) of the one to one assignment with the largest total IoU, each at least IOU."""
    from scipy.optimize import linear_sum_assignment

    if not gt or not pred:
        return []
    m = iou_matrix(np.stack([g[1] for g in gt]), np.stack([p[1] for p in pred]))
    r, c = linear_sum_assignment(-m)
    return [(int(i), int(j)) for i, j in zip(r, c) if m[i, j] >= IOU]


def rate(k: int, n: int) -> Optional[float]:
    return round(k / n, 4) if n else None


def score_clip(gt: dict[str, Any], pred: dict[int, list]) -> dict[str, Any]:
    heights = defaultdict(list)
    for boxes in gt["frames"].values():
        for pid, box, _ in boxes:
            heights[pid].append(box[3] - box[1])
    med = {pid: float(np.median(h)) for pid, h in heights.items()}
    cut = float(np.quantile(list(med.values()), 1 / 3)) if med else 0.0
    back = {pid for pid, h in med.items() if h <= cut}
    tp = fp = fn = 0
    by_vis: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    by_row: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    by_level: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    pair_frames: Counter = Counter()  # (gt person, tracker id) -> frames matched
    gt_frames: Counter = Counter()
    pred_frames: Counter = Counter()
    matched_seq: dict[str, list[tuple[int, int]]] = defaultdict(list)
    matched_boxes: dict[str, list[tuple[int, np.ndarray]]] = defaultdict(list)
    level = {pid: coverage_level(a) for pid, a in gt["people"].items()}
    for f in range(gt["n_frames"]):
        g = gt["frames"].get(f, [])
        p = pred.get(f, [])
        pairs = match_frame(g, p)
        hit_g = {i for i, _ in pairs}
        tp += len(pairs)
        fp += len(p) - len(pairs)
        fn += len(g) - len(pairs)
        for i, (pid, box, attrs) in enumerate(g):
            ok = int(i in hit_g)
            for d, key in ((by_vis, attrs.get("visibility", "unknown")), (by_row, "back" if pid in back else "front and middle"), (by_level, level[pid])):
                d[key][0] += ok
                d[key][1] += 1
            gt_frames[pid] += 1
        for i, j in pairs:
            pid, tid = g[i][0], p[j][0]
            pair_frames[(pid, tid)] += 1
            matched_seq[pid].append((f, tid))
            matched_boxes[pid].append((f, p[j][1]))
        for tid, _, _ in p:
            pred_frames[tid] += 1
    # IDF1 with the one to one assignment of people to tracker ids that maximises matched frames.
    from scipy.optimize import linear_sum_assignment

    pids, tids = sorted(gt_frames), sorted(pred_frames)
    w = np.zeros((len(pids), len(tids)))
    for (pid, tid), n in pair_frames.items():
        w[pids.index(pid), tids.index(tid)] = n
    r, c = linear_sum_assignment(-w) if w.size else ([], [])
    idtp = float(sum(w[i, j] for i, j in zip(r, c)))
    idf1 = 2 * idtp / (sum(gt_frames.values()) + sum(pred_frames.values())) if gt_frames else None
    switches = sum(sum(1 for a, b in zip(seq, seq[1:]) if a[1] != b[1]) for seq in matched_seq.values())
    fragments = sum(max(0, len({t for _, t in seq}) - 1) for seq in matched_seq.values())
    # Share of each person's frames under their most frequent tracker id, by coverage level.
    keep: dict[str, list[float]] = defaultdict(list)
    for pid in pids:
        seq = matched_seq.get(pid, [])
        top = Counter(t for _, t in seq).most_common(1)[0][1] if seq else 0
        keep[level[pid]].append(top / gt_frames[pid])
    return {
        "people": len(pids), "gt_boxes": tp + fn, "pipeline_boxes": tp + fp,
        "detection": {"precision": rate(tp, tp + fp), "recall": rate(tp, tp + fn), "true_positives": tp, "false_positives": fp, "missed": fn,
                      "recall_by_visibility": {k: {"recall": rate(*v), "boxes": v[1]} for k, v in sorted(by_vis.items())},
                      "recall_by_row": {k: {"recall": rate(*v), "boxes": v[1]} for k, v in sorted(by_row.items())},
                      "back_row_people": len(back), "back_row_height_px_at_most": round(cut, 1)},
        "identity": {"idf1": round(idf1, 4) if idf1 is not None else None, "switches": switches, "fragments": fragments,
                     "tracker_ids": len(tids), "people": len(pids)},
        "levels": {lv: {"people": sum(1 for p in pids if level[p] == lv), "recall": rate(*by_level[lv]),
                        "frames_under_main_id": round(float(np.mean(keep[lv])), 4) if keep[lv] else None}
                   for lv in ("open", "partial", "full")},
        "_matched_boxes": matched_boxes, "_level": level,
    }


def attribute_rows(gt: dict[str, Any], matched: dict[str, list], clip: Path, model: Any) -> list[dict[str, Any]]:
    """Per person: PA-100K probabilities and the colour name of the upper body, from up to 8 matched crops."""
    import cv2

    from parallax.modules.search.module import dominant_colours

    want: dict[int, list[tuple[str, np.ndarray]]] = defaultdict(list)
    for pid, rows in matched.items():
        step = max(1, len(rows) // 8)
        for f, box in rows[::step][:8]:
            want[f].append((pid, box))
    crops: dict[str, list[np.ndarray]] = defaultdict(list)
    cap = cv2.VideoCapture(str(clip))
    f = 0
    while want:
        ok, img = cap.read()
        if not ok:
            break
        for pid, box in want.pop(f, []):
            x1, y1, x2, y2 = (int(round(v)) for v in box)
            c = img[max(0, y1):y2, max(0, x1):x2]
            if c.size:
                crops[pid].append(c)
        f += 1
    cap.release()
    out = []
    for pid, cs in crops.items():
        probs = model.probabilities(cs).mean(0)
        votes: Counter = Counter()
        for c in cs:
            h = c.shape[0]
            for name, wt in dominant_colours(c[int(h * 0.18): int(h * 0.55)]):
                votes[COLOUR_MAP.get(name, name)] += wt
        out.append({"person": pid, "probs": {n: float(probs[i]) for i, n in enumerate(model.names)},
                    "upper_colour": votes.most_common(1)[0][0] if votes else None, "gt": gt["people"][pid]})
    return out


def attribute_agreement(rows: list[dict[str, Any]], model: Any) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for attr, (field, yes, no) in ATTRIBUTE_PAIRS.items():
        cells = Counter()
        for r in rows:
            v = r["gt"].get(field)
            if v not in yes | no:
                continue
            said = r["probs"].get(attr, 0.0) >= model.threshold(attr)
            cells[("yes" if v in yes else "no", "yes" if said else "no")] += 1
        n = sum(cells.values())
        out[attr] = {"compared_with": field, "people": n, "agreement": rate(cells[("yes", "yes")] + cells[("no", "no")], n),
                     "annotated_yes": cells[("yes", "yes")] + cells[("yes", "no")], "model_yes_when_annotated_yes": cells[("yes", "yes")],
                     "model_yes_when_annotated_no": cells[("no", "yes")]}
    col = [(r["gt"].get("upper_colour"), r["upper_colour"]) for r in rows
           if r["gt"].get("upper_colour") not in (None, "", "unset", "cannot_see", "multicolour", "other") and r["upper_colour"]]
    out["upper_colour"] = {"compared_with": "upper_colour", "people": len(col), "agreement": rate(sum(a == b for a, b in col), len(col)),
                           "method": "dominant colour of the upper body by nearest reference colour (the platform's colour naming)"}
    return out


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--clips", type=Path, required=True, help="Folder of the cut 5 frames a second clips, such as runs/gt/clips")
    ap.add_argument("--gt", type=Path, required=True, help="Folder holding the CVAT exports <item>.zip")
    ap.add_argument("--items", nargs="+", default=["D001", "D006"])
    ap.add_argument("--site", type=Path, default=ROOT / "configs/sites/campus_real.yaml")
    ap.add_argument("--out", type=Path, required=True, help="Work folder for the detection cache")
    ap.add_argument("--result", type=Path, default=ROOT / "results/gt_pilot_d001_d006.json")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args.out.mkdir(parents=True, exist_ok=True)
    from parallax.core.config import load_settings
    from parallax.modules.search.attributes import OnnxAttributes

    ctx_settings = load_settings(args.site)
    reg_dir = Path(ctx_settings.store.artifacts_dir)
    registry = json.loads((reg_dir / "registry.json").read_text())
    entry = registry["entries"]["search/attributes"]
    attr_bundle = reg_dir / entry["versions"][entry["production"]]["path"].replace("\\", "/")
    model = OnnxAttributes(attr_bundle)

    per_item, all_rows, totals = {}, [], defaultdict(lambda: [0, 0])
    level_people: dict[str, list[float]] = defaultdict(list)
    for item in args.items:
        gt = read_cvat(args.gt / f"{item}.zip")
        clip = args.clips / f"{item}.mp4"
        cache = args.out / f"{item}_detections.pkl"
        if cache.exists():
            pred = pickle.loads(cache.read_bytes())
        else:
            pred = run_pipeline(clip, args.site, gt["n_frames"])
            cache.write_bytes(pickle.dumps(pred))
        s = score_clip(gt, pred)
        rows = attribute_rows(gt, s.pop("_matched_boxes"), clip, model)
        s.pop("_level")
        all_rows += rows
        s["attributes"] = attribute_agreement(rows, model)
        per_item[item] = s
        d = s["detection"]
        totals["tp"][0] += d["true_positives"]
        totals["fp"][0] += d["false_positives"]
        totals["fn"][0] += d["missed"]
    tp, fp, fn = totals["tp"][0], totals["fp"][0], totals["fn"][0]
    pooled_levels = {}
    for lv in ("open", "partial", "full"):
        people = sum(per_item[i]["levels"][lv]["people"] for i in per_item)
        if people < MIN_LEVEL_PEOPLE:
            pooled_levels[lv] = {"people": people, "status": f"insufficient: fewer than {MIN_LEVEL_PEOPLE} people"}
            continue
        pooled_levels[lv] = {"people": people, "status": "reported",
                             "per_clip": {i: per_item[i]["levels"][lv] for i in per_item}}
    attrs = attribute_agreement(all_rows, model)
    result = {
        "title": "Ground truth pilot: pipeline against manual boxes on D001 and D006",
        "module": "perception",
        "description": "RF-DETR and ByteTrack with the campus site settings, scored against the first two dense ground truth clips: detection, identity within each clip, attribute agreement and a split by derived coverage level.",
        "source": f"scripts/gt/pilot_score.py, {time.strftime('%Y-%m-%d')}",
        "data_class": "campus",
        "detector": {"name": ctx_settings.perception.detector, "size": ctx_settings.perception.rfdetr_size, "slice_grid": ctx_settings.perception.slice_grid,
                     "threshold": ctx_settings.perception.detector_threshold, "min_person_height": ctx_settings.perception.min_person_height,
                     "tracker": ctx_settings.perception.tracker, "attributes": model.name},
        "pooled": {"precision": rate(tp, tp + fp), "recall": rate(tp, tp + fn), "levels": pooled_levels, "attributes": attrs},
        "clips": per_item,
        "notes": [
            "A pilot on two 30 second clips of two classrooms: 91 annotated people in all. The rates describe these clips, not the campus.",
            "Back row and coverage level are derived by this script (see its header), not annotated.",
            f"A coverage level with fewer than {MIN_LEVEL_PEOPLE} people is reported as insufficient; the full level has one person.",
            "Attribute agreement is per person, on the attributes the annotation and the model both describe; most annotated lower garments are cannot_see and are left out.",
            "The colour naming is the platform's foreground mask method, not a trained colour model.",
        ],
    }
    det_rows = []
    for i, s in per_item.items():
        d = s["detection"]
        det_rows.append([i, s["people"], d["precision"], d["recall"], d["recall_by_visibility"].get("visible", {}).get("recall"),
                         d["recall_by_visibility"].get("partly_hidden", {}).get("recall"), d["recall_by_visibility"].get("mostly_hidden", {}).get("recall"),
                         d["recall_by_row"].get("back", {}).get("recall"), d["recall_by_row"].get("front and middle", {}).get("recall")])
    result["tables"] = [
        {"title": "Detection at IoU 0.5", "columns": ["Clip", "People", "Precision", "Recall", "Recall, visible", "Recall, partly hidden",
                                                       "Recall, mostly hidden", "Recall, back row", "Recall, front and middle"], "rows": det_rows},
        {"title": "Identity within the clip", "columns": ["Clip", "People", "Tracker ids", "IDF1", "Identity switches", "Fragments"],
         "rows": [[i, s["identity"]["people"], s["identity"]["tracker_ids"], s["identity"]["idf1"], s["identity"]["switches"], s["identity"]["fragments"]]
                  for i, s in per_item.items()]},
        {"title": "By derived coverage level", "columns": ["Clip", "Level", "People", "Detection recall", "Share of frames under the main tracker id"],
         "rows": [[i, lv, s["levels"][lv]["people"],
                   s["levels"][lv]["recall"] if pooled_levels[lv]["status"] == "reported" else "insufficient",
                   s["levels"][lv]["frames_under_main_id"] if pooled_levels[lv]["status"] == "reported" else "insufficient"]
                  for i, s in per_item.items() for lv in ("open", "partial", "full")]},
        {"title": "Attribute agreement per person, both clips", "columns": ["Model attribute", "Compared with", "People", "Agreement"],
         "rows": [[k, v["compared_with"], v["people"], v["agreement"]] for k, v in attrs.items()]},
    ]
    args.result.write_text(json.dumps(result, indent=1, default=float) + "\n")
    print(json.dumps({k: result[k] for k in ("pooled",)}, indent=1, default=float))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
