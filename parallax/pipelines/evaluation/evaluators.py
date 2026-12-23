"""Evaluator functions named by suites.

Every evaluator has the signature ``fn(ctx, suite, bundle_dir) -> dict`` and returns
``{"metrics": {...}, "details": {...}}``. When its data or model is not available it raises
``SkipSuite`` with a reason that says how to make it available, so a missing dataset never
crashes a run.

Paths in ``suite["data"]`` are resolved against the working directory first and the
repository root second.
"""

from __future__ import annotations

import csv
import datetime as dt
import importlib
import inspect
import json
import pickle
import re
import time
from pathlib import Path
from typing import Any, Optional

import numpy as np

from parallax.pipelines.evaluation import metrics as M
from parallax.pipelines.evaluation.runner import SkipSuite

REPO_ROOT = Path(__file__).resolve().parents[3]
IMAGE_EXT = {".jpg", ".jpeg", ".png", ".bmp"}


def resolve_data_path(p: Optional[str | Path]) -> Optional[Path]:
    if not p:
        return None
    path = Path(str(p)).expanduser()
    if path.is_absolute():
        return path
    for base in (Path.cwd(), REPO_ROOT):
        if (base / path).exists():
            return base / path
    return Path.cwd() / path


def _read_json(p: Path) -> dict[str, Any]:
    try:
        return json.loads(p.read_text())
    except (OSError, json.JSONDecodeError):
        return {}


def _read_jsonl(p: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in p.read_text().splitlines() if line.strip()]


# Re-ID retrieval on Market-1501 style folders


def parse_reid_name(name: str, fmt: str, index: int) -> Optional[tuple[int, int]]:
    """Return ``(person_id, camera_id)`` from an image file name, or None for junk images.

    * ``market1501`` and ``generic``: ``0002_c1s1_000451_03.jpg`` gives (2, 1). Person id -1
      marks junk boxes, which the standard protocol excludes. Id 0 (distractors) is kept.
    * ``celebreid``: ``12_3_0.jpg`` gives (12, index). Celeb-reID has no camera labels, so
      every image is its own camera and no gallery entry is removed by the same-camera rule.
    """
    stem = Path(name).stem
    if fmt == "celebreid":
        m = re.match(r"^(-?\d+)_", stem)
        return (int(m.group(1)), index) if m else None
    m = re.match(r"^(-?\d+)_c(\d+)", stem)
    if not m:
        return None
    pid = int(m.group(1))
    if pid == -1:
        return None
    return pid, int(m.group(2))


def list_reid_images(folder: Path, fmt: str, limit: Optional[int] = None) -> tuple[list[Path], np.ndarray, np.ndarray]:
    files = sorted(p for p in folder.iterdir() if p.suffix.lower() in IMAGE_EXT)
    paths, pids, cams = [], [], []
    for i, p in enumerate(files):
        parsed = parse_reid_name(p.name, fmt, i)
        if parsed is None:
            continue
        paths.append(p)
        pids.append(parsed[0])
        cams.append(parsed[1])
        if limit and len(paths) >= limit:
            break
    return paths, np.asarray(pids), np.asarray(cams)


class OnnxEmbedder:
    """Runs a ``reid/appearance`` bundle exactly as the platform's runtime adapter does."""

    def __init__(self, bundle_dir: Path):
        try:
            import onnxruntime as ort
        except ImportError as e:
            raise SkipSuite("onnxruntime is not installed; pip install onnxruntime") from e
        manifest = _read_json(bundle_dir / "manifest.json")
        io, pre = manifest.get("io", {}), manifest.get("preprocess", {})
        model_file = next((f for f in manifest.get("files", {}) if f.endswith(".onnx")), None)
        if not model_file:
            raise SkipSuite(f"bundle {bundle_dir} lists no .onnx file")
        self.session = ort.InferenceSession(str(bundle_dir / model_file), providers=["CPUExecutionProvider"])
        inp = self.session.get_inputs()[0]
        self.input = io.get("input") or inp.name
        self.output = io.get("output") or self.session.get_outputs()[0].name
        self.fixed_batch = inp.shape[0] if isinstance(inp.shape[0], int) else None
        self.h, self.w = [int(x) for x in pre.get("input_size", [256, 128])]
        self.mean = np.asarray(pre.get("mean", [0.485, 0.456, 0.406]), np.float32).reshape(1, 1, 3)
        self.std = np.asarray(pre.get("std", [0.229, 0.224, 0.225]), np.float32).reshape(1, 1, 3)
        self.rgb = str(pre.get("color", "RGB")).upper() == "RGB"
        self.calibration = _read_json(bundle_dir / "calibration.json")

    def preprocess(self, img_bgr: np.ndarray) -> np.ndarray:
        import cv2

        x = cv2.resize(img_bgr, (self.w, self.h), interpolation=cv2.INTER_LINEAR)
        if self.rgb:
            x = cv2.cvtColor(x, cv2.COLOR_BGR2RGB)
        x = (x.astype(np.float32) / 255.0 - self.mean) / self.std
        return x.transpose(2, 0, 1)

    def embed_paths(self, paths: list[Path], batch_size: int = 64) -> np.ndarray:
        import cv2

        bs = self.fixed_batch or batch_size
        outs = []
        for i in range(0, len(paths), bs):
            chunk = [self.preprocess(cv2.imread(str(p))) for p in paths[i:i + bs]]
            n = len(chunk)
            if self.fixed_batch and n < bs:
                chunk += [np.zeros_like(chunk[0])] * (bs - n)
            out = self.session.run([self.output], {self.input: np.stack(chunk).astype(np.float32)})[0][:n]
            outs.append(out.reshape(n, -1))
        emb = np.concatenate(outs) if outs else np.zeros((0, 1), np.float32)
        return emb / (np.linalg.norm(emb, axis=1, keepdims=True) + 1e-12)


def _verification_counts(sim: np.ndarray, q_pids, g_pids, q_cams, g_cams, tau: float, chunk: int = 256) -> dict[str, float]:
    """FAR and FRR at ``tau`` over all valid query and gallery pairs, computed in row chunks."""
    ga = gn = ia = i_n = 0
    for s in range(0, sim.shape[0], chunk):
        S = sim[s:s + chunk]
        same = q_pids[s:s + chunk, None] == g_pids[None, :]
        valid = ~(same & (q_cams[s:s + chunk, None] == g_cams[None, :]))
        acc = S >= tau
        gen = same & valid
        imp = ~same & valid
        ga += int((acc & gen).sum())
        gn += int(gen.sum())
        ia += int((acc & imp).sum())
        i_n += int(imp.sum())
    return {"far": ia / i_n if i_n else float("nan"), "frr": 1 - ga / gn if gn else float("nan")}


def reid_retrieval(ctx: Any, suite: dict[str, Any], bundle_dir: Optional[Path]) -> dict[str, Any]:
    data = suite.get("data", {})
    fmt = data.get("format", "market1501")
    if bundle_dir is None:
        raise SkipSuite(f"no {suite['module']}/{suite.get('component')} bundle is available; import one with the registry and promote it, or pass --bundle")
    root = resolve_data_path(data.get("root"))
    defaults = {"market1501": ("query", "bounding_box_test"), "celebreid": ("query", "gallery"), "generic": ("query", "gallery")}
    qd, gd = defaults.get(fmt, ("query", "gallery"))
    qdir = resolve_data_path(data.get("query_dir")) if data.get("query_dir") else (root / qd if root else None)
    gdir = resolve_data_path(data.get("gallery_dir")) if data.get("gallery_dir") else (root / gd if root else None)
    if not qdir or not gdir or not qdir.is_dir() or not gdir.is_dir():
        fetch = data.get("fetch", "see docs/DATA.md")
        raise SkipSuite(f"dataset not found: expected {qdir} and {gdir} ({fmt} layout). Download it first: {fetch}")
    qp, q_pids, q_cams = list_reid_images(qdir, fmt, data.get("max_query"))
    gp, g_pids, g_cams = list_reid_images(gdir, fmt, data.get("max_gallery"))
    if fmt == "celebreid":
        g_cams = g_cams + (q_cams.max() + 1 if q_cams.size else 0)  # make every camera id unique across both sets
    if not qp or not gp:
        raise SkipSuite(f"no parsable images in {qdir} or {gdir}")
    emb = OnnxEmbedder(Path(bundle_dir))
    t0 = time.time()
    q = emb.embed_paths(qp, int(data.get("batch_size", 64)))
    g = emb.embed_paths(gp, int(data.get("batch_size", 64)))
    embed_s = time.time() - t0
    sim = (q @ g.T).astype(np.float32)
    cmc, n_valid = M.cmc_curve(sim, q_pids, g_pids, q_cams, g_cams, max_rank=10)
    out = {
        "rank1": float(cmc[0]),
        "rank5": float(cmc[4]),
        "rank10": float(cmc[9]),
        "mAP": M.mAP(sim, q_pids, g_pids, q_cams, g_cams),
    }
    tau = emb.calibration.get("tau_accept", data.get("tau_accept"))
    if tau is not None:
        vc = _verification_counts(sim, q_pids, g_pids, q_cams, g_cams, float(tau))
        out.update(far=vc["far"], frr=vc["frr"])
    return {
        "metrics": out,
        "details": {
            "format": fmt,
            "queries": len(qp),
            "queries_with_valid_match": n_valid,
            "gallery": len(gp),
            "tau_accept": tau,
            "embedding_seconds": round(embed_s, 2),
            "images_per_second": round((len(qp) + len(gp)) / max(embed_s, 1e-9), 1),
            "protocol": "single query, same id and same camera gallery entries excluded, junk (-1) removed",
            "uses_bundle": True,
        },
    }


# Anomaly detection


def _load_scores_csv(path: Path) -> tuple[np.ndarray, np.ndarray, list[str]]:
    scores, labels, videos = [], [], []
    with path.open(newline="") as f:
        for row in csv.DictReader(f):
            scores.append(float(row["score"]))
            labels.append(int(float(row["label"])))
            videos.append(str(row.get("video", "")))
    return np.asarray(scores), np.asarray(labels), videos


def _score_features(bundle_dir: Path, X: np.ndarray) -> np.ndarray:
    manifest = _read_json(bundle_dir / "manifest.json")
    fw = manifest.get("framework")
    files = list(manifest.get("files", {}))
    if fw == "onnx":
        import onnxruntime as ort

        f = next(x for x in files if x.endswith(".onnx"))
        sess = ort.InferenceSession(str(bundle_dir / f), providers=["CPUExecutionProvider"])
        out = sess.run(None, {sess.get_inputs()[0].name: X.astype(np.float32)})[0]
        out = np.asarray(out)
        return out[:, -1] if out.ndim == 2 else out.ravel()
    if fw == "sklearn":
        f = next(x for x in files if x.endswith((".pkl", ".joblib")))
        try:
            import joblib

            model = joblib.load(bundle_dir / f)
        except ImportError:
            with open(bundle_dir / f, "rb") as fh:
                model = pickle.load(fh)  # bundles come from our own registry, which checks hashes
        if hasattr(model, "predict_proba"):
            return model.predict_proba(X)[:, -1]
        return model.decision_function(X)
    raise SkipSuite(f"framework '{fw}' is not supported by anomaly_frame_auc; provide a scores CSV instead")


def anomaly_frame_auc(ctx: Any, suite: dict[str, Any], bundle_dir: Optional[Path]) -> dict[str, Any]:
    """Frame-level micro AUC (all frames pooled) and false alarms per hour at the calibrated threshold.

    Inputs, in order of preference:

    * ``data.features``: an ``.npz`` with ``X`` (features), ``labels`` and optionally ``video``,
      scored with the bundle.
    * ``data.scores_csv``: a CSV with columns ``video,frame,score,label`` produced elsewhere
      (for example by a Kaggle notebook or the live pipeline in offline mode).
    """
    data = suite.get("data", {})
    feats = resolve_data_path(data.get("features"))
    csv_path = resolve_data_path(data.get("scores_csv"))
    source = None
    if feats and feats.exists() and bundle_dir is not None:
        z = np.load(feats, allow_pickle=False)
        scores = _score_features(Path(bundle_dir), z["X"])
        labels = z["labels"].astype(int)
        videos = [str(v) for v in z["video"]] if "video" in z else [""] * len(labels)
        source, uses_bundle = str(feats), True
    elif csv_path and csv_path.exists():
        scores, labels, videos = _load_scores_csv(csv_path)
        source, uses_bundle = str(csv_path), False
    else:
        raise SkipSuite(f"no anomaly scores: neither {data.get('features')} (with a bundle) nor {data.get('scores_csv')} exists. "
                        "Export per-frame scores to that CSV, or fetch the dataset with scripts/fetch_avenue.py and run the scorer.")
    fps = float(data.get("fps", 25.0))
    calib = _read_json(Path(bundle_dir) / "calibration.json") if bundle_dir else {}
    thr = calib.get("threshold", data.get("threshold"))
    out = {"frame_auc": M.frame_auc(scores, labels)}
    details: dict[str, Any] = {"source": source, "uses_bundle": uses_bundle, "frames": int(len(scores)), "anomalous_frames": int(labels.sum()),
                               "videos": len(set(videos)), "fps": fps, "threshold": thr, "auc_type": "micro (pooled frames)"}
    if thr is not None:
        pr = M.precision_recall_at(scores, labels, float(thr))
        out.update(precision=pr["precision"], recall=pr["recall"], f1=pr["f1"],
                   false_alarms_per_hour=M.false_alarms_per_hour(scores, labels, float(thr), fps, videos))
    else:
        details["note"] = "no calibrated threshold, so only AUC is reported"
    per_video = {}
    vids = np.asarray(videos)
    for v in sorted(set(videos)):
        m = vids == v
        a = M.frame_auc(scores[m], labels[m])
        if not np.isnan(a):
            per_video[v] = a
    if per_video:
        out["frame_auc_macro"] = float(np.mean(list(per_video.values())))
    details["per_video_auc"] = per_video
    return {"metrics": out, "details": details}


def anomaly_fall_videos(ctx: Any, suite: dict[str, Any], bundle_dir: Optional[Path]) -> dict[str, Any]:
    """Fall detection on held-out Le2i rooms, scored the way the live second look scores it.

    ``data.features`` is the ``m1_fall_features.npz`` written by the Module 1 fall notebook: the
    pose-window features of every Le2i video, from RTMPose at the live pose rate. Only the scenes
    in ``data.scenes`` (rooms no fall model trained on) are scored. Window level: AUC. Video level:
    a video alarms when ``persistence_windows`` consecutive windows reach the bundle's threshold;
    recall, precision and the share of fall-free videos that alarm are reported.
    """
    from parallax.modules.anomaly.module import load_sklearn_model, persisted_max

    if bundle_dir is None:
        raise SkipSuite("no anomaly/fall bundle to score")
    feats = resolve_data_path(suite.get("data", {}).get("features"))
    if not feats or not feats.exists():
        raise SkipSuite(f"fall features not found at {suite.get('data', {}).get('features')}; copy m1_fall_features.npz from the Module 1 Kaggle output")
    z = np.load(feats, allow_pickle=False)
    scenes = set(suite.get("data", {}).get("scenes") or [])
    keep = np.isin(z["le2i_scene"], list(scenes)) if scenes else np.ones(len(z["le2i_y"]), bool)
    model_file = next((p for p in Path(bundle_dir).iterdir() if p.suffix in (".joblib", ".pkl")), None)
    if model_file is None:
        raise SkipSuite("the fall bundle has no scikit-learn model file")
    model = load_sklearn_model(model_file)
    calib = _read_json(Path(bundle_dir) / "calibration.json")
    thr, k = float(calib.get("threshold", 0.5)), int(calib.get("persistence_windows", 1))
    X, y, vids = z["le2i_X"][keep], z["le2i_y"][keep].astype(int), z["le2i_video"][keep]
    p = model.predict_proba(X)[:, 1]
    tp = fp = fn = tn = 0
    for v in sorted(set(vids.tolist())):
        m = vids == v
        order = np.argsort(z["le2i_start"][keep][m])
        alarm = persisted_max(p[m][order], k) >= thr
        fall = bool(z["le2i_video_label"][keep][m][0])
        tp += alarm and fall
        fp += alarm and not fall
        fn += (not alarm) and fall
        tn += (not alarm) and not fall
    metrics = {
        "window_auc": M.frame_auc(p, y),
        "video_recall": tp / max(1, tp + fn),
        "video_precision": tp / max(1, tp + fp) if tp + fp else 0.0,
        "video_false_alarm_rate": fp / max(1, fp + tn),
    }
    details = {"uses_bundle": True, "source": str(feats), "scenes": sorted(scenes), "videos": tp + fp + fn + tn,
               "fall_videos": tp + fn, "threshold": thr, "persistence_windows": k, "confusion": {"tp": tp, "fp": fp, "fn": fn, "tn": tn}}
    return {"metrics": metrics, "details": details}


# Natural-language person search


def _load_search_fn(dotted: str):
    mod, _, fn = dotted.rpartition(".")
    f = getattr(importlib.import_module(mod), fn)
    try:
        accepts_bundle = "bundle_dir" in inspect.signature(f).parameters
    except (TypeError, ValueError):
        accepts_bundle = False
    return f, accepts_bundle


def _ids(res: list[Any]) -> list[str]:
    return [r if isinstance(r, str) else str(r.get("tracklet_id") or r.get("key")) for r in res]


def search_recall(ctx: Any, suite: dict[str, Any], bundle_dir: Optional[Path]) -> dict[str, Any]:
    """Recall at 1, 5 and 10 and mean reciprocal rank for text-to-person search.

    ``data.queries`` is a JSONL file of ``{"query": str, "positives": [tracklet ids]}``. The
    ranking comes from, in order: ``data.results`` (JSONL of ``{"query", "ranked": [ids]}``),
    ``data.search_fn`` (a dotted path to ``fn(ctx, query, k, bundle_dir=None)`` returning ids
    or dicts with ``tracklet_id``), or a precomputed ``"vector"`` in each query line searched
    against the store's ``search_tracklet`` collection. Only a ``search_fn`` that accepts
    ``bundle_dir`` produces evidence about a candidate bundle; the other two sources rank with
    whatever model produced them, so the gate does not count them.
    """
    data = suite.get("data", {})
    qpath = resolve_data_path(data.get("queries"))
    if not qpath or not qpath.exists():
        raise SkipSuite(f"query file not found: {data.get('queries')}. Build it from RSTPReid test captions (see docs/EVALUATION.md).")
    queries = _read_jsonl(qpath)
    k = int(data.get("k", 10))
    ranked: list[list[str]] = []
    source = None
    uses_bundle = False
    rpath = resolve_data_path(data.get("results"))
    if rpath and rpath.exists():
        by_q = {r["query"]: [str(x) for x in r["ranked"]] for r in _read_jsonl(rpath)}
        ranked = [by_q.get(q["query"], []) for q in queries]
        source = f"results file {rpath}"
    elif data.get("search_fn"):
        try:
            fn, accepts_bundle = _load_search_fn(data["search_fn"])
        except (ImportError, AttributeError) as e:
            raise SkipSuite(f"search function {data['search_fn']} is not importable: {e}") from e
        kw = {"bundle_dir": bundle_dir} if accepts_bundle else {}
        ranked = [_ids(fn(ctx, q["query"], k, **kw)) for q in queries]
        source = f"search_fn {data['search_fn']}"
        uses_bundle = accepts_bundle and bundle_dir is not None
    elif queries and all("vector" in q for q in queries):
        ranked = [[r["key"] for r in ctx.store.search("search_tracklet", np.asarray(q["vector"]), k=k)] for q in queries]
        source = "store collection search_tracklet"
    else:
        raise SkipSuite("no way to rank: give data.results, data.search_fn, or a vector per query")
    positives = [[str(p) for p in q.get("positives", [])] for q in queries]
    return {
        "metrics": {
            "recall_at_1": M.recall_at_k(ranked, positives, 1),
            "recall_at_5": M.recall_at_k(ranked, positives, 5),
            "recall_at_10": M.recall_at_k(ranked, positives, 10),
            "mrr": M.mean_reciprocal_rank(ranked, positives),
        },
        "details": {"queries": len(queries), "source": source, "uses_bundle": uses_bundle},
    }


def search_attributes(ctx: Any, suite: dict[str, Any], bundle_dir: Optional[Path]) -> dict[str, Any]:
    """Per attribute precision, recall and F1 of a ``search/attributes`` bundle on PA-100K.

    The images of ``data.split`` (the test split by default, at most ``data.max_images``) are scored
    through the same preprocessing as the live search, and each search attribute is decided at the
    bundle's own threshold, so the numbers describe what an attribute filter will keep. ``mA`` is the
    mean of the positive and negative recall per attribute, the usual pedestrian attribute measure.
    Only the attributes the bundle offers for search are scored.
    """
    if bundle_dir is None:
        raise SkipSuite("no search/attributes bundle to score; import one with the registry, or pass --bundle")
    data = suite.get("data", {})
    ann_path = resolve_data_path(data.get("annotation"))
    img_dir = resolve_data_path(data.get("images"))
    if not ann_path or not ann_path.exists() or not img_dir or not img_dir.is_dir():
        raise SkipSuite(f"PA-100K not found at {data.get('annotation')} and {data.get('images')}; "
                        "kaggle datasets download yuulind/pa-100k -p data/pa100k --unzip")
    import cv2
    from scipy.io import loadmat

    from parallax.modules.search.attributes import OnnxAttributes

    ann = loadmat(str(ann_path))
    split = data.get("split", "test")
    files = [str(f[0][0]) for f in ann[f"{split}_images_name"]]
    labels = ann[f"{split}_label"].astype(np.int8)
    names = [str(a[0][0]) for a in ann["attributes"]]
    limit = int(data.get("max_images", len(files)))
    files, labels = files[:limit], labels[:limit]
    model = OnnxAttributes(bundle_dir)
    cols = [n for n in model.search_terms if n in names and n in model.names]
    if not cols:
        raise SkipSuite("the bundle offers no PA-100K attribute for search")
    probs = np.zeros((len(files), len(cols)), np.float32)
    batch = int(data.get("batch", 64))
    for s in range(0, len(files), batch):
        crops = [cv2.imread(str(img_dir / f)) for f in files[s:s + batch]]
        if any(c is None for c in crops):
            raise SkipSuite(f"an image of the {split} split is missing under {img_dir}")
        p = model.probabilities(crops)
        probs[s:s + len(crops)] = p[:, [model.names.index(c) for c in cols]]
    per: dict[str, dict[str, float]] = {}
    for j, c in enumerate(cols):
        y = labels[:, names.index(c)] == 1
        pred = probs[:, j] >= model.threshold(c)
        tp, fp, fn = int((pred & y).sum()), int((pred & ~y).sum()), int((~pred & y).sum())
        tn = int((~pred & ~y).sum())
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        ma = 0.5 * (rec + (tn / (tn + fp) if tn + fp else 0.0))
        per[c] = {"threshold": model.threshold(c), "precision": round(prec, 4), "recall": round(rec, 4),
                  "f1": round(f1, 4), "mA": round(ma, 4), "positives": int(y.sum())}
    f1s = [v["f1"] for v in per.values()]
    return {
        "metrics": {
            "mA": float(np.mean([v["mA"] for v in per.values()])),
            "macro_f1": float(np.mean(f1s)),
            "min_f1": float(min(f1s)),
        },
        "details": {"images": len(files), "split": split, "attributes": per, "model": model.name, "uses_bundle": True},
    }


# Orchestrator


SCRIPTED_MODEL = "scripted-offline-planner"


def orchestrator_soundness(ctx: Any, suite: dict[str, Any], bundle_dir: Optional[Path]) -> dict[str, Any]:
    """Evidential soundness, abstention and exact replay of recorded cases."""
    data = suite.get("data", {})
    cases = ctx.store.query("case", limit=int(data.get("max_cases", 100000)), newest_first=True)
    if not cases:
        raise SkipSuite("no case documents in the store; run the live demo or ask the orchestrator a question first")
    # Cases closed by the scripted planner are not the reasoning agent and are never results
    # (CLAUDE.md rule 6), so they are left out and counted.
    # A case run again on an intact log (scripts/rerun_site_cases.py) replaces the old one, which is counted, not scored.
    superseded = [c for c in cases if c.get("superseded_by")]
    cases = [c for c in cases if not c.get("superseded_by")]
    # Cases of the agent case suite (scripts/agent/agent_case_suite.py), including its ablation runs,
    # are scored by that suite, not as live cases.
    suite_cases = [c for c in cases if c.get("suite")]
    cases = [c for c in cases if not c.get("suite")]
    scripted = [c for c in cases if c.get("model") == SCRIPTED_MODEL]
    cases = [c for c in cases if c.get("model") != SCRIPTED_MODEL]
    if not cases:
        raise SkipSuite(f"all {len(scripted)} cases in the store were closed by the scripted planner, which is not the reasoning agent")
    sound = M.evidential_soundness(cases)
    closed = [c for c in cases if c.get("verdict")]
    insufficient = sum(1 for c in closed if c.get("verdict") == "insufficient")
    out: dict[str, Any] = {
        "evidential_soundness": sound["evidential_soundness"],
        "insufficient_rate": insufficient / len(closed) if closed else float("nan"),
        "cases": len(cases),
    }
    details: dict[str, Any] = {**{k: v for k, v in sound.items() if k != "evidential_soundness"}, "closed_cases": len(closed),
                               "scripted_cases_excluded": len(scripted),
                               "superseded_cases_excluded": len(superseded),
                               "suite_cases_excluded": len(suite_cases)}
    try:
        from parallax.orchestrator.replay import replay_case  # written by the orchestrator owner
    except ImportError as e:
        details["replay"] = f"skipped: parallax.orchestrator.replay.replay_case is not available ({e})"
    else:
        n = int(data.get("max_replays", 50))
        results, failures = [], []
        for c in closed[:n]:
            try:
                r = replay_case(ctx, c["case_id"])
            except Exception as e:  # a crashing replay is a failed replay
                r = {"ok": False, "error": f"{type(e).__name__}: {e}"}
            results.append(r)
            if not r.get("ok"):
                failures.append({"case_id": c["case_id"], **{k: r.get(k) for k in ("original_verdict", "replayed_verdict", "error", "reason", "chain_ok")}})
        out["replay_success_rate"] = M.replay_success_rate(results)
        details["replayed"] = len(results)
        details["replay_failures"] = failures[:20]
    apath = resolve_data_path(data.get("abstention_file"))
    if apath and apath.exists():
        rows = _read_jsonl(apath)
        eff = M.abstention_effect([(r["with"], r["truth"]) for r in rows], [(r["without"], r["truth"]) for r in rows])
        out.update(eff)
    return {"metrics": out, "details": details}


# Multi-camera, cross-day identity on the live demo


def mtmc_identity(ctx: Any, suite: dict[str, Any], bundle_dir: Optional[Path]) -> dict[str, Any]:
    """MTMC IDF1 and identity error counts from stored tracklets carrying ground truth.

    Each tracklet with a ``gt_identity`` contributes ``n_frames`` observations of the pair
    ``(gt_identity, global_id)``; a tracklet without a ``global_id`` counts as missed.

    Unknown-person handling: a person who was not enrolled should receive a new provisional id
    the first time they appear, never an existing person's id. ``unknown_new_id_rate`` is the
    fraction of such newcomers whose first tracklet got a global id that no earlier tracklet
    had. Newcomers are every ground-truth identity, unless ``data.enrolled`` (a list of ids)
    or ``data.enrollment_end_ts`` (identities first seen before it count as enrolled) narrows it.

    ``cross_day_consistency`` is, for every person seen on more than one day, the fraction of
    later days on which their most frequent global id equals the one from their first day.
    """
    data = suite.get("data", {})
    rows = ctx.store.query("tracklet", limit=int(data.get("max_tracklets", 2_000_000)), newest_first=False)
    cams = set(data.get("camera_ids") or [])
    rows = [r for r in rows if r.get("gt_identity") is not None and (not cams or r.get("camera_id") in cams)]
    if not rows:
        raise SkipSuite("no tracklets with gt_identity in the store; run the demo pipeline on footage with ground truth first")
    rows.sort(key=lambda r: (float(r.get("start_ts") or 0.0), str(r.get("tracklet_id"))))
    gt = [str(r["gt_identity"]) for r in rows]
    pred = [str(r["global_id"]) if r.get("global_id") else None for r in rows]
    w = [max(1, int(r.get("n_frames") or 1)) for r in rows]
    idm = M.identity_metrics(gt, pred, w)
    switches = M.id_switches(gt, pred)

    enrolled = set(str(x) for x in (data.get("enrolled") or []))
    cutoff = data.get("enrollment_end_ts")
    first_seen: dict[str, dict[str, Any]] = {}
    used_before: set[str] = set()
    newcomers = new_ok = 0
    for r, g, p in zip(rows, gt, pred):
        if g not in first_seen:
            first_seen[g] = r
            is_new = g not in enrolled and (cutoff is None or float(r.get("start_ts") or 0) > float(cutoff))
            if is_new and p is not None:
                newcomers += 1
                if p not in used_before:
                    new_ok += 1
        if p is not None:
            used_before.add(p)

    offset = dt.timedelta(hours=float(data.get("utc_offset_hours", 5.0)))
    by_person_day: dict[str, dict[str, dict[str, int]]] = {}
    for r, g, p, wt in zip(rows, gt, pred, w):
        if p is None:
            continue
        day = (dt.datetime.fromtimestamp(float(r.get("start_ts") or 0), dt.timezone.utc) + offset).date().isoformat()
        by_person_day.setdefault(g, {}).setdefault(day, {})
        by_person_day[g][day][p] = by_person_day[g][day].get(p, 0) + wt
    later = consistent = 0
    for days in by_person_day.values():
        if len(days) < 2:
            continue
        ordered = sorted(days)
        top = lambda d: max(sorted(days[d]), key=lambda k: days[d][k])
        ref = top(ordered[0])
        for d in ordered[1:]:
            later += 1
            consistent += int(top(d) == ref)

    out = {
        "idf1": idm["idf1"],
        "idp": idm["idp"],
        "idr": idm["idr"],
        "id_switches": switches,
        "splits": idm["splits"],
        "merges": idm["merges"],
        "wrong_id_rate": idm["wrong_id_rate"],
        "merged_share": idm["merged_share"],
        "split_share": idm["split_share"],
        "majority_accuracy": idm["majority_accuracy"],
        "unknown_new_id_rate": new_ok / newcomers if newcomers else float("nan"),
        "cross_day_consistency": consistent / later if later else float("nan"),
    }
    return {
        "metrics": out,
        "details": {
            "tracklets": len(rows),
            "identities": len(set(gt)),
            "cameras": sorted({str(r.get("camera_id")) for r in rows}),
            "missed_tracklets": sum(1 for p in pred if p is None),
            "newcomers": newcomers,
            "person_days_after_first": later,
            "matching": idm["matching"],
        },
    }


# Live monitoring without labels

FEED_DROP_RE = re.compile(r"(feed|camera|stream).*(drop|lost|offline|stall)", re.IGNORECASE)
_KIND_RE = re.compile(r'"kind":\s*"([^"]*)"')
# Per log file: how far it has been read and the times of the dropped-feed records found so far.
_DROP_SCAN: dict[str, tuple[int, list[float]]] = {}


def _feed_drop_times(path: Any) -> list[float]:
    """Times of the dropped-feed records in an event log, reading only what was appended since the
    last call. The live monitors run on every metrics scrape, and parsing a long log from the start
    each time took the processing thread's time away from the live wall."""
    p = Path(path)
    if not p.exists():
        return []
    key = str(p.resolve())
    size = p.stat().st_size
    offset, times = _DROP_SCAN.get(key, (0, []))
    if size < offset:  # the log was replaced or reset
        offset, times = 0, []
    with p.open("rb") as f:
        f.seek(offset)
        for raw in f:
            if not raw.endswith(b"\n"):
                break  # a record still being written; read it next time
            offset += len(raw)
            m = _KIND_RE.search(raw.decode("utf-8", "replace"))
            if m and FEED_DROP_RE.search(m.group(1)):
                times.append(float(json.loads(raw).get("ts") or 0.0))
    _DROP_SCAN[key] = (offset, times)
    return times


def compute_live_monitors(ctx: Any, since_ts: Optional[float] = None) -> dict[str, Any]:
    """Label-free quality signals from the store and the event log.

    * ``escalation_rate``: share of events that reached Tier 3 (escalated, resolved or insufficient).
    * ``insufficient_rate``: share of closed cases where the agent abstained.
    * ``corrections_per_case``: operator corrections divided by cases; a rising value means the
      operators disagree with the system more often.
    * ``score_drift``: mean event score in the second half of the window minus the first half;
      a large absolute value suggests the scene or the model has drifted.
    * ``dropped_feeds``: log records whose kind mentions a dropped, lost or offline feed.
    """
    events = ctx.store.query("event", ts_from=since_ts, limit=1_000_000, newest_first=False)
    cases = ctx.store.query("case", ts_from=since_ts, limit=1_000_000, newest_first=False)
    corrections = ctx.store.query("correction", ts_from=since_ts, limit=1_000_000, newest_first=False)
    tier3 = {"escalated", "resolved", "insufficient"}
    esc = sum(1 for e in events if e.get("status") in tier3 or int(e.get("tier") or 1) >= 3)
    closed = [c for c in cases if c.get("verdict")]
    ins = sum(1 for c in closed if c.get("verdict") == "insufficient")
    ev_sorted = sorted(events, key=lambda e: float(e.get("ts_start") or 0))
    scores = np.asarray([float(e.get("score") or 0.0) for e in ev_sorted])
    half = len(scores) // 2
    drift = float(scores[half:].mean() - scores[:half].mean()) if half >= 1 else float("nan")
    dropped = sum(1 for ts in _feed_drop_times(ctx.log.path) if since_ts is None or ts >= since_ts)
    return {
        "events": len(events),
        "cases": len(cases),
        "escalation_rate": esc / len(events) if events else float("nan"),
        "insufficient_rate": ins / len(closed) if closed else float("nan"),
        "corrections_per_case": len(corrections) / len(cases) if cases else float("nan"),
        "score_drift": drift,
        "score_drift_abs": abs(drift) if not np.isnan(drift) else float("nan"),
        "dropped_feeds": dropped,
    }


def live_monitors(ctx: Any, suite: dict[str, Any], bundle_dir: Optional[Path]) -> dict[str, Any]:
    data = suite.get("data", {})
    since = None
    if data.get("window_hours"):
        # The window ends at the newest record, not the wall clock, so replayed footage whose
        # timestamps are in the past is monitored the same way as a live feed.
        newest = [d.get("ts_start") for d in ctx.store.query("event", limit=1)]
        ref = max([float(x) for x in newest if x] or [time.time()])
        since = ref - float(data["window_hours"]) * 3600.0
    m = compute_live_monitors(ctx, since)
    if m["events"] == 0 and m["cases"] == 0:
        raise SkipSuite("no events or cases in the store yet; start the live pipeline first")
    return {"metrics": m, "details": {"window_hours": data.get("window_hours")}}
