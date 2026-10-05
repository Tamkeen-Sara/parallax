"""Stage 6: freeze the splits before anyone labels anything.

Splits are assigned to groups of clips, never to individual frames or clips. A group is one
camera on one day at one site. Neighbouring frames of the same camera are almost identical, so
splitting by frame would put near-duplicates in train and test and inflate every result.

Rules:

* Every clip from a site listed in ``holdout_sites`` (Site B) goes to ``holdout_<site>``.
  These are never trained on or tuned on; they measure cross-site generalisation, which is
  the gap the project is built around.
* The remaining groups are ordered by a seeded hash and assigned to train, val and test by
  the configured ratios.
* Once written, an assignment is frozen. Re-running the stage keeps every existing group
  where it is and only assigns groups that are new, so adding footage never moves a clip from
  test into train.
* A gold seed set (clips from train that experts label first to calibrate the guidelines)
  and a hidden audit set (clips from every split that are re-labelled independently to
  measure label quality) are sampled deterministically. The audit list is written to its own
  file and must not be shared with annotators.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from parallax.pipelines.data.common import read_json, stable_rank, write_json

FROZEN_FILE = "splits/frozen_groups.json"


def group_key(clip: dict[str, Any]) -> str:
    return f"{clip['site']}|{clip['camera_id']}|{clip['day']}"


def _assign_new(keys: list[str], ratios: dict[str, float], seed: str) -> dict[str, str]:
    names = ["train", "val", "test"]
    total = sum(max(0.0, float(ratios.get(n, 0.0))) for n in names) or 1.0
    bounds, acc = [], 0.0
    for n in names:
        acc += max(0.0, float(ratios.get(n, 0.0))) / total
        bounds.append((acc, n))
    ordered = sorted(keys, key=lambda k: stable_rank(seed, k))
    out = {}
    for i, k in enumerate(ordered):
        pos = (i + 0.5) / len(ordered)
        out[k] = next((n for b, n in bounds if pos < b), names[-1])
    return out


def run_split(manifest, work: Path, segment: dict[str, Any]) -> dict[str, Any]:
    cfg = manifest.stage_settings("split")
    seed = str(cfg.get("seed", "parallax"))
    holdout = set(manifest.holdout_sites)
    frozen: dict[str, str] = read_json(work / FROZEN_FILE, default={}) or {}

    clips = segment["clips"]
    groups = sorted({group_key(c) for c in clips})
    new_regular = []
    for g in groups:
        if g in frozen:
            continue
        site = g.split("|", 1)[0]
        if site in holdout:
            frozen[g] = f"holdout_{site}"
        else:
            new_regular.append(g)
    frozen.update(_assign_new(new_regular, cfg, seed))
    write_json(work / FROZEN_FILE, dict(sorted(frozen.items())))

    assignments = {c["clip_id"]: frozen[group_key(c)] for c in clips}

    n_gold = int(cfg.get("gold_seed_clips", 4))
    train_clips = sorted((c["clip_id"] for c in clips if assignments[c["clip_id"]] == "train"), key=lambda k: stable_rank(seed + ":gold", k))
    gold = sorted(train_clips[:n_gold])
    rest = sorted((c["clip_id"] for c in clips if c["clip_id"] not in set(gold)), key=lambda k: stable_rank(seed + ":audit", k))
    n_audit = int(round(float(cfg.get("audit_fraction", 0.1)) * len(clips)))
    if cfg.get("audit_fraction", 0.1) and len(clips) >= 2:
        n_audit = max(1, n_audit)
    audit = sorted(rest[:n_audit])
    write_json(work / "splits" / "audit_hidden.json", {"note": "Hidden audit set. Do not share with annotators.", "clips": audit})

    counts: dict[str, int] = {}
    for s in assignments.values():
        counts[s] = counts.get(s, 0) + 1
    group_table = {g: frozen[g] for g in groups}
    return {
        "settings": cfg,
        "holdout_sites": sorted(holdout),
        "groups": group_table,
        "assignments": dict(sorted(assignments.items())),
        "gold_seed": gold,
        "audit_hidden": audit,
        "counts": dict(sorted(counts.items())),
    }
