"""C3: an appearance bundle on the official CHIRLA person Re-ID benchmark.

The protocol follows the CHIRLA repository (benchmark/reid/evaluate_reid.py) so that our numbers sit
beside the published baselines:

- Four scenarios: long_term, multi_camera, multi_camera_long_term and reappearance.
- In each scenario the queries of subset test_k are ranked against the gallery of subset train_k.
  Subsets test_0 and train_0 are reserved for development and left out of the reported number.
- Closed set: a query whose person id is negative (an unknown person) or absent from the gallery is
  dropped. The gallery is never filtered, and no same camera or same sequence match is removed.
- Cosine similarity on L2 normalised embeddings, no flip and no test time augmentation.
- Rank-1 and mAP are computed per query, averaged over the queries of a subset, then averaged with
  equal weight over the subsets of a scenario, and printed as percentages.

CHIRLA is public data (CC BY 4.0). The images are downloaded into data/chirla, which is ignored by
git. The Hugging Face dataset is gated, so the token comes from the usual Hugging Face login.

Usage:
    python scripts/c3_chirla_benchmark.py fetch
    python scripts/c3_chirla_benchmark.py run --bundle artifacts/reid/appearance/<version> --out runs/c3/<name>.json
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np

REPO = "bdager/CHIRLA"
SCENARIOS = ("long_term", "multi_camera", "multi_camera_long_term", "reappearance")
PATH_RE = re.compile(
    r"benchmark/reid/(?P<scenario>[a-z_]+)/(?P<split>train|test)/(?P<subset>(?:train|test)_\d+)/"
    r"(?P<seq>seq_\d+)/imgs/(?P<camera>[^/]+)/(?P<pid>-?\d+)/[^/]+\.png$"
)


@dataclass(frozen=True)
class Crop:
    """One benchmark image, described by the fields its repository path carries."""

    path: str
    scenario: str
    split: str
    subset: str
    k: int
    seq: str
    camera: str
    pid: int


def parse_path(path: str) -> Crop | None:
    """Read scenario, split, subset, sequence, camera and person id from a benchmark path."""
    m = PATH_RE.search(path.replace("\\", "/"))
    if not m:
        return None
    subset = m["subset"]
    return Crop(path, m["scenario"], m["split"], subset, int(subset.rsplit("_", 1)[1]), m["seq"], m["camera"], int(m["pid"]))


def reported(crop: Crop) -> bool:
    """Subset 0 of each split is for development only and never enters the reported number."""
    return crop.k != 0


def average_precision(matches: np.ndarray) -> float:
    """AP of one ranked relevance list, 0 when the list holds no true match (as in the CHIRLA code)."""
    n = int(matches.sum())
    if n == 0:
        return 0.0
    hits = np.cumsum(matches)
    precision = hits / np.arange(1, len(matches) + 1)
    return float(precision[matches == 1].sum() / n)


def evaluate_pair(q_emb: np.ndarray, q_ids: np.ndarray, g_emb: np.ndarray, g_ids: np.ndarray, topk=(1, 5, 10)) -> dict | None:
    """Closed set CMC and mAP of one query subset against its gallery subset.

    Returns None when no query belongs to a person in the gallery, so the subset is left out of the
    scenario average, as the CHIRLA script does.
    """
    keep = (q_ids >= 0) & np.isin(q_ids, g_ids)
    if not keep.any():
        return None
    q = q_emb[keep] / np.linalg.norm(q_emb[keep], axis=1, keepdims=True)
    g = g_emb / np.linalg.norm(g_emb, axis=1, keepdims=True)
    sim = q @ g.T
    cmc = np.zeros(len(topk))
    aps = []
    for i, pid in enumerate(q_ids[keep]):
        matches = (g_ids[np.argsort(-sim[i], kind="stable")] == pid).astype(int)
        for j, k in enumerate(topk):
            cmc[j] += matches[:k].sum() > 0
        aps.append(average_precision(matches))
    n = int(keep.sum())
    return {"queries": n, "dropped_queries": int((~keep).sum()), "gallery": int(len(g_ids)),
            **{f"rank{k}": float(cmc[j] / n) for j, k in enumerate(topk)}, "mAP": float(np.mean(aps))}


def evaluate_scenario(crops: list[Crop], emb: np.ndarray) -> dict:
    """Pair test_k with train_k for every reported k and average the subsets with equal weight."""
    by_subset: dict[tuple[str, int], list[int]] = defaultdict(list)
    for i, c in enumerate(crops):
        if reported(c):
            by_subset[(c.split, c.k)].append(i)
    ids = np.array([c.pid for c in crops])
    subsets = {}
    for k in sorted({k for split, k in by_subset if split == "test"}):
        qi, gi = by_subset.get(("test", k), []), by_subset.get(("train", k), [])
        if not qi or not gi:
            continue
        r = evaluate_pair(emb[qi], ids[qi], emb[gi], ids[gi])
        if r is not None:
            subsets[f"test_{k}"] = r
    out = {"subsets": subsets}
    for key in ("rank1", "rank5", "rank10", "mAP"):
        out[key] = float(np.mean([s[key] for s in subsets.values()])) if subsets else float("nan")
    return out


def local_path(out: Path, repo_path: str) -> Path:
    """CHIRLA folder names carry clock times with colons, which Windows refuses, so they become hyphens."""
    return out / repo_path.replace(":", "-")


def list_crops() -> list[Crop]:
    from huggingface_hub import HfApi

    files = HfApi().list_repo_files(REPO, repo_type="dataset")
    return [c for c in (parse_path(f) for f in files if f.startswith("benchmark/reid/")) if c and reported(c)]


def fetch(out: Path, workers: int) -> int:
    """Download every reported benchmark image. Files already on disk are skipped, so a stopped
    download resumes. Files come through the plain download address, one request each, because the
    file system interface spends an API call per file and the API allows only 1,000 calls in five
    minutes; a refused request waits for the time the server names and tries again."""
    import time

    import requests
    from huggingface_hub import get_token, hf_hub_url

    crops = list_crops()
    token = get_token()
    headers = {"Authorization": f"Bearer {token}"} if token else {}

    def one(c: Crop) -> None:
        dest = local_path(out, c.path)
        if dest.exists() and dest.stat().st_size > 0:
            return
        dest.parent.mkdir(parents=True, exist_ok=True)
        url = hf_hub_url(REPO, c.path, repo_type="dataset")
        for attempt in range(8):
            try:
                r = requests.get(url, headers=headers, timeout=60)
            except requests.RequestException:
                # A dropped connection is retried after a pause that grows with each attempt.
                time.sleep(5 * (attempt + 1))
                continue
            if r.status_code == 429:
                time.sleep(float(r.headers.get("Retry-After", 30)) + 1)
                continue
            r.raise_for_status()
            tmp = dest.with_name(dest.name + ".part")
            tmp.write_bytes(r.content)
            tmp.replace(dest)
            return
        raise RuntimeError(f"no answer after 8 tries: {c.path}")

    with ThreadPoolExecutor(workers) as pool:
        for n, _ in enumerate(pool.map(one, crops), 1):
            if n % 1000 == 0:
                print(f"{n} of {len(crops)} images", flush=True)
    (out / "benchmark" / "reid" / "c3_listing.json").write_text(json.dumps([c.path for c in crops]), encoding="utf-8")
    print(f"{len(crops)} images in {out}")
    return len(crops)


def run(data: Path, bundle: Path, out: Path, batch: int) -> dict:
    import cv2

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from parallax.modules.reid.embedders import OnnxAppearanceEmbedder

    listing = json.loads((data / "benchmark" / "reid" / "c3_listing.json").read_text(encoding="utf-8"))
    crops = [c for c in (parse_path(p) for p in listing) if c]
    emb_model = OnnxAppearanceEmbedder(bundle)
    emb = np.zeros((len(crops), emb_model.dim), np.float32)
    for s in range(0, len(crops), batch):
        imgs = [cv2.imread(str(local_path(data, c.path))) for c in crops[s : s + batch]]
        if any(im is None for im in imgs):
            raise FileNotFoundError("a benchmark image is missing; run the fetch step first")
        emb[s : s + len(imgs)] = emb_model.embed(imgs)
        if (s // batch) % 20 == 0:
            print(f"embedded {s + len(imgs)} of {len(crops)}", flush=True)
    result = {"benchmark": "CHIRLA person Re-ID, official four scenario protocol, closed set",
              "embedder": emb_model.name, "bundle": str(bundle).replace("\\", "/"),
              "training_data": emb_model.manifest.get("licence", {}).get("data"),
              "input_size": [emb_model.h, emb_model.w], "images": len(crops), "scenarios": {}}
    for sc in SCENARIOS:
        idx = [i for i, c in enumerate(crops) if c.scenario == sc]
        result["scenarios"][sc] = evaluate_scenario([crops[i] for i in idx], emb[idx])
    means = [result["scenarios"][sc] for sc in SCENARIOS]
    result["mean_rank1"] = float(np.mean([m["rank1"] for m in means]))
    result["mean_mAP"] = float(np.mean([m["mAP"] for m in means]))
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    for sc in SCENARIOS:
        r = result["scenarios"][sc]
        print(f"{sc}: Rank-1 {100 * r['rank1']:.2f}, mAP {100 * r['mAP']:.2f} over {len(r['subsets'])} subsets")
    return result


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fetch")
    f.add_argument("--out", default="data/chirla")
    f.add_argument("--workers", type=int, default=8)
    r = sub.add_parser("run")
    r.add_argument("--data", default="data/chirla")
    r.add_argument("--bundle", required=True)
    r.add_argument("--out", required=True)
    r.add_argument("--batch", type=int, default=64)
    a = p.parse_args(argv)
    if a.cmd == "fetch":
        fetch(Path(a.out), a.workers)
    else:
        run(Path(a.data), Path(a.bundle), Path(a.out), a.batch)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
