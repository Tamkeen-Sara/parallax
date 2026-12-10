"""Module 2 laboratory: cache perception once, then replay Re-ID settings in seconds.

Running the live pipeline over a site re-does detection, tracking, pose and the appearance model
for every frame, which takes an hour or more on a CPU. The Re-ID decisions themselves take a few
seconds. This tool separates the two:

``build`` runs shared perception and the appearance embedder over every recording of a site and
stores, per sampled frame, each person's box, local track id, keypoints, ground-truth identity
and appearance embedding.

``run`` replays the cached frames through the real ``ReIDModule``: it calibrates on the first
recording day only, exactly as ``parallax reid calibrate`` does, then processes every day and
scores the result with the ``mtmc-identity-demo`` suite's evaluator. Settings can be overridden
with ``--set reid.max_tracklet_seconds=40`` and similar dotted keys, so variants are compared on
identical perception.

    python scripts/module2/reid_lab.py build --site configs/sites/chirla.yaml --pose rtmpose --appearance 2026.10.06-060501
    python scripts/module2/reid_lab.py run --cache runs/reid_lab/chirla_rtmpose_2026.10.06-060501.pkl --set reid.routing_half_life_hours=48
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import pickle
import sys
import tempfile
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Optional

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from parallax.core.config import load_settings  # noqa: E402
from parallax.core.schemas import Observation  # noqa: E402


def build(site: str, out: Optional[str], pose: Optional[str], appearance: Optional[str], device: str) -> Path:
    from parallax.core.bundle import Registry
    from parallax.perception.cache import build_cache

    settings = load_settings(site)
    if pose:
        settings.perception.pose = pose
        settings.perception.device = device
    bundle_dir = Registry(settings.store.artifacts_dir).resolve("reid", "appearance", appearance) if appearance else None
    if appearance and bundle_dir is None:
        raise SystemExit(f"appearance bundle {appearance} is not in the registry at {settings.store.artifacts_dir}")
    path = Path(out or ROOT / "runs" / "reid_lab" / f"{settings.site}_{settings.perception.pose}_{appearance or 'histogram'}.pkl")
    build_cache(settings, path, bundle_dir, appearance)
    with open(path, "rb") as fh:
        data = pickle.load(fh)
    data["meta"]["site_file"] = site
    with open(path, "wb") as fh:
        pickle.dump(data, fh)
    print(json.dumps(data["meta"]), "->", path)
    return path


class CachedEmbedder:
    """Returns the cached embeddings of the frame being replayed, in the cached order."""

    def __init__(self, name: str, calibration: Optional[dict] = None):
        self.name = name
        self.calibration = calibration or {}
        self.next: np.ndarray = np.zeros((0, 1), np.float32)
        self.owner = None  # the ReIDModule, whose _due lists the people embedded on this frame

    def embed(self, crops: list) -> np.ndarray:
        rows = self.next[self.owner._due] if self.owner is not None else self.next
        assert len(crops) == len(rows), "cached frame and replayed frame disagree"
        return rows.astype(np.float32)


def _set(cfg: dict, dotted: str, value: Any) -> None:
    parts = dotted.split(".")
    node = cfg
    for p in parts[:-1]:
        node = node.setdefault(p, {})
    node[parts[-1]] = yaml.safe_load(value) if isinstance(value, str) else value


def _replay(module, sessions: list[list[dict]], days: Optional[int] = None, live: Optional[list] = None) -> None:
    from parallax.modules.base import FrameContext

    images: dict[tuple, np.ndarray] = {}
    for frames in sessions[:days] if days else sessions:
        last = 0.0
        for f in frames:
            shape = tuple(f["shape"])
            img = images.setdefault(shape, np.zeros((*shape, 3), np.uint8))
            persons = [Observation(**p) for p in f["persons"]]
            module.embedder.next = f["embs"]
            fc = FrameContext(f["camera_id"], f["frame_idx"], f["ts"], img, persons, [], channels=dict(f.get("channels") or {}))
            module.on_frame(fc)
            if live is not None:
                for o in persons:
                    if o.gt_identity:
                        live.append((o.gt_identity, fc.track_labels.get(o.local_track_id, {})))
            last = f["ts"]
        module.flush(last + 1)


def _context(settings, tmp: Path):
    from parallax.core.context import Context

    settings.store.url = f"sqlite:///{tmp / 'p.db'}"
    settings.store.evidence_dir = str(tmp / "evidence")
    settings.store.eventlog_path = str(tmp / "log.jsonl")
    return Context.from_settings(settings)


def _module(settings, tmp: Path, embedder_name: str, embedder_cal: dict, gait_bundle: Optional[str]):
    from parallax.core.bundle import Registry
    from parallax.modules.reid.module import ReIDModule

    ctx = _context(settings, tmp)
    if gait_bundle:
        reg = Registry(tmp / "artifacts")
        imp = reg.import_bundle(gait_bundle)
        reg.promote("reid", "gait", imp["version"], gate={"note": "reid_lab"})
        ctx.registry = reg
    # The module loads a cheap histogram embedder, which is replaced by the cache before any frame.
    # The site's own perception cache is not read either: the lab feeds the cache it was given.
    settings.reid.embedder = "histogram"
    settings.perception.cache = None
    m = ReIDModule()
    m.load(ctx)
    m.embedder = CachedEmbedder(embedder_name, embedder_cal)
    m.embedder.owner = m
    return ctx, m


def _save_memo(module) -> None:
    """Keep the gait vectors this replay computed when ``reid.gait_memo_record`` is on, so the next
    replay of the same cache skips the gait model; the live runtime does the same at its end."""
    memo = getattr(module.gait, "memo", None)
    if memo is not None and getattr(memo, "record", False):
        memo.save()


def run(cache: str, sets: list[str], gait_bundle: Optional[str] = None, quiet: bool = False, site: Optional[str] = None,
        embedder_calibration: Optional[str] = None) -> dict[str, Any]:
    from parallax.modules.reid.calibrate import calibrate
    from parallax.modules.reid.gallery import Gallery
    from parallax.pipelines.evaluation.evaluators import mtmc_identity

    with open(cache, "rb") as fh:
        data = pickle.load(fh)
    meta, sessions = data["meta"], data["sessions"]
    raw = yaml.safe_load(Path(site or meta.get("site_file") or meta["site"]).read_text())
    for s in sets:
        k, v = s.split("=", 1)
        _set(raw, k, v)
    emb_cal = {}
    if embedder_calibration:
        # The appearance bundle's own calibration, given directly where the registry does not hold
        # the bundle (a Kaggle run of the lab).
        emb_cal = json.loads(Path(embedder_calibration).read_text())
    elif meta.get("appearance"):
        from parallax.core.bundle import Registry

        bdir = Registry(raw.get("store", {}).get("artifacts_dir", "artifacts")).resolve("reid", "appearance", meta["appearance"])
        cal_p = Path(bdir) / "calibration.json" if bdir else None
        emb_cal = json.loads(cal_p.read_text()) if cal_p and cal_p.exists() else {}

    # Windows keeps the SQLite files open until the engines are disposed, so cleanup may lag.
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
        tmp = Path(td)
        cfg_path = tmp / "site.yaml"
        raw.setdefault("reid", {})["site_calibration"] = None
        cfg_path.write_text(yaml.safe_dump(raw))
        settings = load_settings(cfg_path)

        # 1. Calibrate on the first recording day only, as `parallax reid calibrate --days 1` does.
        _, cal_module = _module(settings, tmp / "cal", meta["embedder"], emb_cal, gait_bundle)
        collected = []
        cal_module.listeners.append(collected.append)
        _replay(cal_module, sessions, days=1)
        _save_memo(cal_module)
        cal = calibrate(cal_module.gallery, collected)
        cal.update({"embedder": meta["embedder"], "gait": cal_module.gait.name})
        cal_file = tmp / "calibration.json"
        cal_file.write_text(json.dumps(cal))

        # 2. Process every day with the site calibration.
        settings = load_settings(cfg_path)
        settings.reid.site_calibration = str(cal_file)
        ctx, module = _module(settings, tmp / "run", meta["embedder"], emb_cal, gait_bundle)
        # load() read the calibration with the histogram embedder's name; apply it to the cached embedder.
        calib = dict(emb_cal)
        calib.update({k: cal[k] for k in ("tau_accept", "tau_reject", "margin_ambiguous", "camera_norm_lambda") if k in cal})
        module.gallery = Gallery(settings.reid, module.gait, calib)
        if module.gait.calibratable and "gait_centre" in cal:
            module.gait.set_calibration(cal["gait_centre"], cal["gait_scale"])
        live: list = []
        _replay(module, sessions, live=live)
        _save_memo(module)
        suite = yaml.safe_load((ROOT / "configs" / "suites" / "mtmc_demo.yaml").read_text())
        res = mtmc_identity(ctx, suite, None)
        ctx.store.engine.dispose()
        cal_module.ctx.store.engine.dispose()
    metrics = {k: round(v, 3) if isinstance(v, float) else v for k, v in res["metrics"].items()}
    metrics["live_label_accuracy"] = round(_live_accuracy(live), 3)
    shown = [lab.get("global_id") if lab else None for _, lab in live]
    metrics["live_no_id_share"] = round(sum(1 for g in shown if not g) / max(1, len(shown)), 3)
    out = {"sets": sets, "calibration": {k: cal.get(k) for k in ("tau_accept", "tau_reject", "eer", "gait_eer")}, "metrics": metrics}
    if not quiet:
        print(json.dumps(out))
    return out


def _live_accuracy(live: list) -> float:
    """Share of person-frames whose on-screen id is the id that person carries most often.

    This is what an operator sees: P1 should stay P1. Each ground-truth person is mapped to the
    global id shown most often on them, and a frame counts as correct when that id is shown.
    Frames with no id yet (still "..." or "new?") count as wrong.
    """
    by_person: dict[str, list[Optional[str]]] = defaultdict(list)
    for gt, lab in live:
        gid = lab.get("global_id") if lab else None
        by_person[gt].append(gid)
    used: set[str] = set()
    correct = total = 0
    for gt, gids in sorted(by_person.items(), key=lambda kv: -len(kv[1])):
        counts = defaultdict(int)
        for g in gids:
            if g and g not in used:
                counts[g] += 1
        best = max(counts, key=counts.get) if counts else None
        if best:
            used.add(best)
        correct += sum(1 for g in gids if g == best and best)
        total += len(gids)
    return correct / max(1, total)


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--site", required=True)
    b.add_argument("--out")
    b.add_argument("--pose", default=None)
    b.add_argument("--appearance", default=None, help="registry version of the reid/appearance bundle; histogram when omitted")
    b.add_argument("--device", default="cpu")
    r = sub.add_parser("run")
    r.add_argument("--cache", required=True)
    r.add_argument("--set", dest="sets", action="append", default=[])
    r.add_argument("--gait", default=None, help="path to a reid/gait bundle zip")
    r.add_argument("--site", default=None, help="site file; needed for caches built elsewhere, such as on Kaggle")
    r.add_argument("--embedder-calibration", default=None, help="the appearance bundle's calibration.json, when the registry here does not hold the bundle")
    a = ap.parse_args(argv)
    if a.cmd == "build":
        build(a.site, a.out, a.pose, a.appearance, a.device)
    else:
        run(a.cache, a.sets, a.gait, site=a.site, embedder_calibration=a.embedder_calibration)
    return 0


if __name__ == "__main__":
    sys.exit(main())
