"""C2, the MEVID half: appearance bundles on the MEVID video Re-ID test protocol, on a Kaggle GPU.

MEVID (Davila et al., WACV 2023) is clothing change video person Re-ID on MEVA footage. Its test
split has 316 query tracklets and 1,438 gallery tracklets, and the protocol follows MARS: for each
query, gallery tracklets of the same person seen by the same camera are left out, and the rest are
ranked by similarity. The paper's best baseline in Table 2 is CAL with 27.1 mAP and 52.5 Rank-1,
trained on the MEVID training split.

Our bundles were never trained on MEVID, so every number here is cross dataset and is reported as
such beside the paper. Three appearance bundles are compared: the clothing change model of C2
(Market-1501, Celeb-reID and PRCC), the clean Market-1501 model of C1, and the production model
(tuned on CHIRLA). A tracklet is the mean of its L2 normalised frame embeddings, at most 64 evenly
spaced frames, the same frames the compact copy of MEVID keeps. Besides the overall number, the
script reports the clothing change setting (gallery tracklets in the query's own outfit are also
left out) and the same clothes setting (only gallery tracklets in the query's outfit count).

The images come from a public Kaggle copy of the official MEVID release (bornoroy/mevid-compact),
which stores the chosen JPEG frames in a pack file with an index. This script reads that pack with
its own code. MEVID is public research data; nothing from campus footage is involved.

    python scripts/kaggle_c2_mevid.py
"""

from __future__ import annotations

import argparse
import inspect
import json
import re
import shutil
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

# The bundle versions compared, with the name each one has in the results.
BUNDLES = {
    "2026.10.07-061608": "clothing change model (C2: Market-1501, Celeb-reID, PRCC)",
    "2026.12.09-205807": "Market-1501 model, both CLIP-ReID stages (C1)",
    "2026.11.10-181557": "production model (tuned on CHIRLA)",
}
PAPER = {"method": "CAL", "mAP": 0.271, "rank1": 0.525, "rank5": 0.665, "rank10": 0.737, "rank20": 0.807,
         "source": "MEVID, WACV 2023, Table 2 (arXiv 2211.04656)"}

NAME_RE = re.compile(r"^(\d{4})O(\d{3})C(\d+)T(\d+)F(\d+)")


def even_idx(n: int, k: int) -> list[int]:
    """At most k evenly spaced indices of n frames, the rule the compact MEVID copy used."""
    if not k or n <= k:
        return list(range(n))
    return [int(i) for i in np.linspace(0, n - 1, k).round().astype(int)]


def name_offset(info: np.ndarray, names: list[str]) -> int:
    """Whether the track table's start and end are 0 or 1 based offsets into the name list."""
    for off in (0, 1):
        rows = info[:50]
        ok = 0
        for r in rows:
            i = int(r[0]) - off
            m = NAME_RE.match(names[i]) if 0 <= i < len(names) else None
            ok += bool(m and int(m.group(1)) == int(r[2]))
        if ok >= 0.9 * len(rows):
            return off
    raise ValueError("the track table does not match the name list")


def evaluate(q_feat: np.ndarray, g_feat: np.ndarray, q: np.ndarray, g: np.ndarray, mode: str = "all") -> dict:
    """MARS style CMC and mAP on L2 normalised tracklet features.

    ``q`` and ``g`` hold one row per tracklet: person id, outfit id, camera id. A gallery tracklet of
    the query's person and camera is always left out. ``mode`` "cc" also leaves out the query's own
    outfit (clothing change), and "sc" keeps only the query's own outfit among true matches (same
    clothes). A query with no true match left is not counted.
    """
    sim = q_feat @ g_feat.T
    ranks = {1: 0, 5: 0, 10: 0, 20: 0}
    aps, n = [], 0
    for i in range(len(q)):
        pid, outfit, cam = q[i]
        drop = (g[:, 0] == pid) & (g[:, 2] == cam)
        if mode == "cc":
            drop |= (g[:, 0] == pid) & (g[:, 1] == outfit)
        elif mode == "sc":
            drop |= (g[:, 0] == pid) & (g[:, 1] != outfit)
        keep = ~drop
        order = np.argsort(-sim[i][keep], kind="stable")
        match = (g[keep][order, 0] == pid)
        if not match.any():
            continue
        n += 1
        first = int(np.argmax(match))
        for k in ranks:
            ranks[k] += first < k
        hits = np.cumsum(match)
        prec = hits[match] / (np.flatnonzero(match) + 1)
        aps.append(float(prec.mean()))
    out = {f"rank{k}": (v / n if n else 0.0) for k, v in ranks.items()}
    out.update(mAP=float(np.mean(aps)) if aps else 0.0, queries=n)
    return out


CELL = r'''import glob, json, subprocess, sys, time
from pathlib import Path
T0 = time.time()
def log(msg):
    print(f"[{(time.time() - T0) / 60:6.1f} min] {msg}", flush=True)
def pip(*a):
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", *a], check=True)
pip("--no-deps", sorted(glob.glob("/kaggle/input/**/parallax-*.whl", recursive=True))[-1])
pip("python-dotenv", "typer", "onnxruntime-gpu")

import re
import cv2, numpy as np
from parallax.modules.reid.embedders import OnnxAppearanceEmbedder

BUNDLES = __BUNDLES__
PAPER = __PAPER__
NAME_RE = re.compile(r"^(\d{4})O(\d{3})C(\d+)T(\d+)F(\d+)")
__FUNCS__

root = Path(glob.glob("/kaggle/input/**/MEVID/mevid_packed.json", recursive=True)[0]).parent
names = [x.strip() for x in open(root / "test_name.txt") if x.strip()]
info = np.loadtxt(root / "track_test_info.txt", dtype=np.int64, ndmin=2)
q_idx = np.loadtxt(root / "query_IDX.txt", dtype=np.int64, ndmin=1).reshape(-1)
if q_idx.max() >= len(info):
    q_idx = q_idx - 1
qs = set(int(i) for i in q_idx)
off = name_offset(info, names)
cap = json.loads((root / "mevid_packed.json").read_text())["max_test_frames"]
idx = np.load(root / "packs" / "mevid_test.pack.idx.npz")
where = {k.decode(): (int(o), int(n)) for k, o, n in zip(idx["keys"], idx["off"], idx["len"])}
pack = open(root / "packs" / "mevid_test.pack.bin", "rb")
tracks = []
for i, r in enumerate(info):
    seg = names[int(r[0]) - off:int(r[1]) - off + 1]
    keys = [f"bbox_test/{seg[j][:4]}/{seg[j]}" for j in even_idx(len(seg), cap)]
    keys = [k for k in keys if k in where]
    if keys:
        tracks.append((i, keys, int(r[2]), int(r[3]), int(r[4])))
log(f"{len(info)} test tracklets, {len(tracks)} with frames, {len(qs)} queries, {sum(len(t[1]) for t in tracks)} frames, offset {off}")

def frames(keys):
    out = []
    for k in keys:
        o, n = where[k]
        pack.seek(o)
        out.append(cv2.imdecode(np.frombuffer(pack.read(n), np.uint8), cv2.IMREAD_COLOR))
    return out

found = {}
for p in glob.glob("/kaggle/input/**/manifest.json", recursive=True):
    m = json.loads(Path(p).read_text())
    if m.get("module") == "reid" and m.get("component") == "appearance":
        found[m["version"]] = Path(p).parent
meta = np.array([[t[2], t[3], t[4]] for t in tracks])
is_q = np.array([t[0] in qs for t in tracks])
result = {"benchmark": "MEVID test split, MARS protocol (same person and camera left out), tracklet = mean of up to 64 frame embeddings",
          "paper": PAPER, "tracklets": len(tracks), "queries": int(is_q.sum()), "gallery": int((~is_q).sum()), "models": {}}
for version, label in BUNDLES.items():
    assert version in found, f"bundle {version} is not in the attached dataset"
    emb = OnnxAppearanceEmbedder(found[version])
    log(f"{version}: providers {emb.sess.get_providers()}")
    feat = np.zeros((len(tracks), emb.dim), np.float32)
    for n, t in enumerate(tracks):
        f = emb.embed(frames(t[1]))
        f = f / np.linalg.norm(f, axis=1, keepdims=True).clip(1e-12)
        m = f.mean(0)
        feat[n] = m / max(np.linalg.norm(m), 1e-12)
        if n % 300 == 0:
            log(f"  {n} of {len(tracks)} tracklets")
    rec = {"label": label, "name": emb.name}
    for mode in ("all", "cc", "sc"):
        rec[mode] = evaluate(feat[is_q], feat[~is_q], meta[is_q], meta[~is_q], mode)
    result["models"][version] = rec
    log(f"{version}: {json.dumps(rec)}")
result["minutes"] = round((time.time() - T0) / 60, 1)
Path("/kaggle/working/c2_mevid.json").write_text(json.dumps(result, indent=2))
print(json.dumps(result, indent=2))
'''


def notebook() -> dict:
    """The kernel notebook: one cell, with the pure functions of this file pasted in."""
    funcs = "\n\n".join(inspect.getsource(f) for f in (even_idx, name_offset, evaluate))
    src = CELL.replace("__BUNDLES__", repr(BUNDLES)).replace("__PAPER__", repr(PAPER)).replace("__FUNCS__", funcs)
    return {"cells": [{"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": src}],
            "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "language_info": {"name": "python"}},
            "nbformat": 4, "nbformat_minor": 5}


def stage_bundles(dataset: str, stage: Path) -> Path:
    """Zip the compared appearance bundles into a dataset folder (Kaggle unpacks the zips)."""
    if stage.exists():
        shutil.rmtree(stage)
    stage.mkdir(parents=True)
    for version in BUNDLES:
        src = ROOT / "artifacts" / "reid" / "appearance" / version
        if not (src / "manifest.json").exists():
            raise SystemExit(f"bundle {version} is not in the local registry")
        shutil.make_archive(str(stage / f"reid_appearance_{version}"), "zip", src)
    (stage / "dataset-metadata.json").write_text(json.dumps({"title": dataset.split("/")[1], "id": dataset, "licenses": [{"name": "other"}]}, indent=2))
    return stage


def main(argv: list[str] | None = None) -> int:
    from parallax.pipelines.training import kaggle as kg
    from parallax.pipelines.training import kaggle_runner as kr

    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--mevid", default="bornoroy/mevid-compact")
    ap.add_argument("--bundles", default="tamkeensara/c2-appearance-bundles", help="private dataset that carries the compared bundles")
    ap.add_argument("--no-upload", action="store_true", help="the bundles dataset is already current")
    ap.add_argument("--slug", default="tamkeensara/c2-mevid-eval")
    ap.add_argument("--no-wait", action="store_true")
    a = ap.parse_args(argv)
    work = Path("runs/kaggle") / a.slug.split("/")[-1]
    work.mkdir(parents=True, exist_ok=True)
    nb_path = work / f"{a.slug.split('/')[-1]}.ipynb"
    nb_path.write_text(json.dumps(notebook(), indent=1), encoding="utf-8")
    # About 1 GB of bundles takes longer than the default command timeout to upload on a slow line.
    cli = kg.KaggleCLI(timeout=7200)
    if not a.no_upload:
        stage = stage_bundles(a.bundles, (ROOT / "runs" / "kaggle" / a.bundles.replace("/", "__") / "data").resolve())
        try:
            cli.run("datasets", "status", a.bundles)
            print(cli.run("datasets", "version", "-p", str(stage), "-m", "C2 appearance bundles", "--dir-mode", "zip").strip())
        except kg.KaggleError:
            print(cli.run("datasets", "create", "-p", str(stage), "--dir-mode", "zip").strip())
    # A kernel pushed while its dataset is still being processed can sit queued for hours. Kaggle's
    # status call is refused (403) for some new private datasets; a dataset whose files can be listed
    # has been processed, so that listing is the fallback check.
    try:
        kg.wait_dataset_ready(a.bundles, cli)
    except kg.KaggleError:
        if "model.onnx" not in cli.run("datasets", "files", a.bundles):
            raise
    print(f"notebook {nb_path}")
    if a.no_wait:
        return 0
    rec = kr.run_notebook(nb_path, datasets=[a.mevid, a.bundles], gpu=True, internet=True, out=work, slug=a.slug,
                          file_pattern=r"\.json$|\.log$", on_status=lambda st, t: print(f"[{t / 60:6.1f} min] {st}", flush=True))
    print(f"{rec['kernel']} {rec['status']}; {len(rec['files'])} files in {work / 'output'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
