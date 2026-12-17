"""Model assisted shortlist for global identity linking (section 3 of the checklist, "ledger,
mapping, timetable narrowing"). BUILD_SPEC.md lists this as not yet built; this is that script.

It never decides a global identity. It only narrows the work: for each pair of ground truth
clips, it embeds every annotated local id's own boxes with the production appearance model,
scores every cross-clip pair by cosine similarity, and writes the whole clip pair's few highest
scoring pairs into the work area's ``runs/gt/possible_queue.csv`` (seeded from the clean,
header-only template in ``docs/gt/templates/`` the first time it is run; real candidate rows
never go into the committed template itself) for a person to open and confirm by eye. A flat
similarity cutoff, and each person's own best few matches, were both tried on D001 against D006
and both failed: the score spread for two clips with no shared student section runs from about
0.4 to 0.9 with no clear gap, so a fixed threshold either floods the queue or misses the closest
pairs, and a per person shortlist still touches nearly everyone, since the smeared scores give
most people a plausible looking "best match" that means nothing. A fixed, whole matrix top n is
what actually stays short regardless of how many people are in the clips. Each queued pair also
carries its percentile rank among every pair compared, a plain descriptive number, not a claim
that it is a real match: a "natural gap" check was tried and dropped, since even pure noise at
this scale puts its own top fraction several standard deviations above the rest, so that check
would have called a gap real whether or not it was. Every local id with no candidate in the
shortlist gets a "new" row in ``mapping.csv`` instead, the open-set default.
Nothing here reads or prints the boxes themselves, only numbers computed from them, so a
reviewer, not this script, is the one who ever looks at a crop.

Timetable narrowing: the two clips' own section, course and room are compared, and the result
notes whether the timetable gives any reason to expect the same person in both (such as two
sections an instructor or TA might both appear in) or not (two disjoint student sections). A
disjoint pair still gets scored, since staff and visitors are not confined to one section, but
the note says plainly that no shared student cohort is expected, so a reviewer reads a found
candidate as more likely staff, or a false positive, than a classmate.

    python scripts/gt/global_id_shortlist.py --items D001,D006 --clips runs/gt/clips \
        --gt "data/Annotated GT" --site configs/sites/campus_gpu.yaml \
        --schedule docs/gt/schedule_v1.csv --top-n 15
"""

from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path
from typing import Any, Optional

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

sys.path.insert(0, str(ROOT / "scripts" / "gt"))
from pilot_score import read_cvat  # noqa: E402

QUEUE_COLUMNS = ["session_a", "local_a", "session_b", "local_b", "candidate_global_id", "reason", "sections", "resolved"]
MAPPING_COLUMNS = ["session_id", "local_id", "global_id", "status", "linked_by", "date", "assisted", "helper_model",
                    "perceived_gender", "role", "role_evidence", "evidence_note", "mapping_version"]


def embed_people(gt: dict[str, Any], clip: Path, embedder: Any, max_frames: int = 8) -> dict[str, np.ndarray]:
    """One averaged appearance vector per local id, from up to `max_frames` of its own boxes."""
    import cv2

    from parallax.modules.reid.module import crop

    by_pid: dict[str, list[tuple[int, np.ndarray]]] = {}
    for f, rows in gt["frames"].items():
        for pid, box, _attrs in rows:
            by_pid.setdefault(pid, []).append((f, box))
    want: dict[int, list[tuple[str, np.ndarray]]] = {}
    for pid, rows in by_pid.items():
        step = max(1, len(rows) // max_frames)
        for f, box in rows[::step][:max_frames]:
            want.setdefault(f, []).append((pid, box))
    crops: dict[str, list[np.ndarray]] = {}
    cap = cv2.VideoCapture(str(clip))
    f = 0
    while want:
        ok, img = cap.read()
        if not ok:
            break
        for pid, box in want.pop(f, []):
            c = crop(img, list(box))
            if c.size:
                crops.setdefault(pid, []).append(c)
        f += 1
    cap.release()
    out = {}
    for pid, cs in crops.items():
        vecs = embedder.embed(cs)
        out[pid] = np.asarray(vecs, np.float32).mean(axis=0)
    return out


def global_top_n(sim: np.ndarray, n: int) -> list[tuple[int, int]]:
    """The n highest scoring (a, b) pairs in the whole matrix.

    Neither a flat similarity threshold nor each person's own best few matches works here: on
    D001 against D006 this appearance model's scores for two clips with no shared student section
    spread from about 0.4 to 0.9, and a per person top-k still ends up touching nearly everyone,
    since the smeared scores give most people a plausible-looking "best match" that means nothing.
    A small, fixed, whole-matrix top n instead gives a short list bounded by a constant, not by how
    many people are in the clips.

    A natural-gap check was tried and dropped: even pure noise of this size puts its own top
    0.5 to 1 percent several standard deviations above the rest, so a z-score margin reads as a
    "real gap" whether or not there is one, which would be a false reassurance. Each candidate's
    percentile rank among every pair compared is reported instead, a plain descriptive fact rather
    than a claim about significance, and it is on the reviewer and the timetable note, not a
    statistical test, to judge whether a given score means anything.
    """
    if sim.size == 0:
        return []
    flat = sim.flatten()
    order = np.argsort(-flat)[:n]
    return [(int(i) // sim.shape[1], int(i) % sim.shape[1]) for i in order]


def percentile_rank(sim: np.ndarray, score: float) -> float:
    """Share of every pair in the matrix that this score is at or above."""
    return float((sim <= score).mean()) * 100.0 if sim.size else 0.0


def cosine_matrix(a: dict[str, np.ndarray], b: dict[str, np.ndarray]) -> tuple[list[str], list[str], np.ndarray]:
    ka, kb = sorted(a), sorted(b)
    if not ka or not kb:
        return ka, kb, np.zeros((len(ka), len(kb)))
    ma = np.stack([a[k] for k in ka])
    mb = np.stack([b[k] for k in kb])
    ma = ma / (np.linalg.norm(ma, axis=1, keepdims=True) + 1e-9)
    mb = mb / (np.linalg.norm(mb, axis=1, keepdims=True) + 1e-9)
    return ka, kb, ma @ mb.T


def timetable_note(schedule_rows: list[dict[str, str]], item_a: str, item_b: str) -> tuple[str, str]:
    """(sections label, narrowing note) for a pair of items, read from the GT schedule."""
    by_item = {r["item_id"]: r for r in schedule_rows}
    a, b = by_item.get(item_a), by_item.get(item_b)
    if a is None or b is None:
        return f"{item_a} vs {item_b}", "no schedule row for one of these items; timetable narrowing skipped"
    label = f"{item_a}: {a['section']} {a['course']} {a['room']} {a['date']}; {item_b}: {b['section']} {b['course']} {b['room']} {b['date']}"
    if a["section"] == b["section"]:
        note = "same section on the timetable; a shared student is plausible"
    else:
        note = ("different sections; no shared student cohort expected on the timetable, so a candidate here "
                "is more likely a staff member who appears in both, or a false positive, than a classmate")
    return label, note


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--items", default="D001,D006", help="comma separated GT item ids, compared pairwise")
    ap.add_argument("--clips", type=Path, default=ROOT / "runs/gt/clips")
    ap.add_argument("--gt", type=Path, default=ROOT / "data/Annotated GT")
    ap.add_argument("--site", type=Path, default=ROOT / "configs/sites/campus_gpu.yaml")
    ap.add_argument("--schedule", type=Path, default=ROOT / "docs/gt/schedule_v1.csv")
    ap.add_argument("--queue", type=Path, default=ROOT / "runs/gt/possible_queue.csv",
                     help="working sheet in the gitignored work area, not the clean template this starts from")
    ap.add_argument("--mapping", type=Path, default=ROOT / "runs/gt/mapping.csv",
                     help="working sheet in the gitignored work area, not the clean template this starts from")
    ap.add_argument("--top-n", type=int, default=15, help="the n highest scoring pairs in the whole clip pair are queued, a fixed count regardless of how many people are in the clips")
    args = ap.parse_args(argv)

    from parallax.core.config import load_settings
    from parallax.core.context import Context
    from parallax.modules.reid.embedders import build_embedder

    settings = load_settings(args.site)
    ctx = Context.from_settings(settings)
    bdir = ctx.bundle_dir("reid", "appearance")
    if bdir is None:
        raise SystemExit("No appearance bundle is promoted; nothing to embed with.")
    embedder = build_embedder("bundle", bdir)

    items = [x.strip() for x in args.items.split(",") if x.strip()]
    schedule_rows = []
    if args.schedule.exists():
        with open(args.schedule, newline="", encoding="utf-8") as f:
            schedule_rows = list(csv.DictReader(f))

    embeds: dict[str, dict[str, np.ndarray]] = {}
    gts: dict[str, dict[str, Any]] = {}
    for item in items:
        gt = read_cvat(args.gt / f"{item}.zip")
        clip = args.clips / f"{item}.mp4"
        if not clip.exists():
            print(f"skip {item}: no clip at {clip}")
            continue
        gts[item] = gt
        embeds[item] = embed_people(gt, clip, embedder)
        print(f"{item}: {len(embeds[item])} people embedded")

    queue_rows: list[dict[str, str]] = []
    today = time.strftime("%Y-%m-%d")
    for i, item_a in enumerate(items):
        for item_b in items[i + 1:]:
            if item_a not in embeds or item_b not in embeds:
                continue
            ka, kb, sim = cosine_matrix(embeds[item_a], embeds[item_b])
            label, note = timetable_note(schedule_rows, item_a, item_b)
            chosen = global_top_n(sim, args.top_n)
            for ia, ib in sorted(chosen, key=lambda p: -sim[p]):
                score = float(sim[ia, ib])
                pct = percentile_rank(sim, score)
                queue_rows.append({
                    "session_a": item_a, "local_a": ka[ia], "session_b": item_b, "local_b": kb[ib],
                    "candidate_global_id": "",
                    "reason": f"appearance similarity {score:.3f}, {pct:.1f}th percentile of every pair compared, "
                              f"one of the top {args.top_n} in the clip; a model shortlist, not a verified match; {note}",
                    "sections": label, "resolved": "",
                })
            print(f"{item_a} vs {item_b}: top {len(chosen)} pairs queued ({note})")

    args.queue.parent.mkdir(parents=True, exist_ok=True)
    existed = args.queue.exists() and args.queue.stat().st_size > 0
    with open(args.queue, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=QUEUE_COLUMNS)
        if not existed:
            w.writeheader()
        w.writerows(queue_rows)
    print(f"{len(queue_rows)} candidate rows appended to {args.queue}")

    queued_by_item: dict[str, set[str]] = {item: set() for item in items}
    for r in queue_rows:
        queued_by_item[r["session_a"]].add(r["local_a"])
        queued_by_item[r["session_b"]].add(r["local_b"])

    mapping_rows: list[dict[str, str]] = []
    for item in items:
        if item not in gts:
            continue
        for pid in sorted(gts[item]["people"]):
            possible = pid in queued_by_item.get(item, set())
            mapping_rows.append({
                "session_id": item, "local_id": pid, "global_id": "",
                "status": "possible" if possible else "new",
                "linked_by": "", "date": today, "assisted": "true", "helper_model": embedder.name,
                "perceived_gender": "", "role": "", "role_evidence": "", "evidence_note": "",
                "mapping_version": "shortlist-v1",
            })
    args.mapping.parent.mkdir(parents=True, exist_ok=True)
    existed = args.mapping.exists() and args.mapping.stat().st_size > 0
    with open(args.mapping, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=MAPPING_COLUMNS)
        if not existed:
            w.writeheader()
        w.writerows(mapping_rows)
    print(f"{len(mapping_rows)} mapping rows appended to {args.mapping} ({sum(1 for r in mapping_rows if r['status'] == 'possible')} possible, "
          f"{sum(1 for r in mapping_rows if r['status'] == 'new')} new)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
