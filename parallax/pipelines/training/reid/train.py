"""Module 2 appearance training: train, evaluate, calibrate, export to ONNX, write the bundle.

Needs torch and torchvision (and open_clip for the CLIP backbone). Called through
``parallax.pipelines.training.runner.train``; do not import this module at package import time.

One run goes through these stages, each printed with timings so a Kaggle log is readable:

1. Resolve and read the datasets. Training identities are pooled across training datasets and
   a share of them is held out as the calibration split, so thresholds are fitted on people the
   network never saw, as in deployment.
2. With ``prompt_stage`` on, CLIP-ReID stage one: cache every training image's CLIP feature, then
   learn a text description per identity with both CLIP towers frozen (``prompt.py``).
3. Train with P x K batches, label-smoothed identity loss on the BNNeck plus batch-hard triplet
   loss (and, after stage one, image to text cross entropy against the identities' text features),
   linear warmup then cosine decay, and mixed precision on CUDA.
4. Evaluate rank-1, rank-5 and mAP on the query and gallery splits of every evaluation dataset.
5. Calibrate ``tau_accept``, ``tau_reject`` and ``margin_ambiguous`` on the held-out split.
6. Export ONNX, check it against torch with onnxruntime, and write the bundle.
"""

from __future__ import annotations

import json
import math
import random
import time
import uuid
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader

from parallax.core.bundle import export_bundle
from parallax.pipelines.training.common import TrainResult, git_commit, platform_info
from parallax.pipelines.training.config import DatasetSpec, TrainConfig
from parallax.pipelines.training.reid.calibrate import calibrate
from parallax.pipelines.training.reid.datasets import ReidSplits, Sample, discover_root, listing_fingerprint, read_dataset
from parallax.pipelines.training.reid.losses import BatchHardTripletLoss, id_loss
from parallax.pipelines.training.reid.metrics import rank_metrics
from parallax.pipelines.training.reid.model import build_model, load_clip, preprocess_stats
from parallax.pipelines.training.reid.torchdata import ImageDataset, PKBatchSampler, build_transforms, extract_features
from parallax.pipelines.training.reid.export import export_onnx, onnx_parity

DEFAULT_LICENCE = {
    "code": "Apache-2.0",
    "weights": "Fine-tuned from OpenAI CLIP ViT-B/16 (MIT licence)",
    "data": "Trained on research datasets; check each dataset's terms before any non-research use",
}


def _log(msg: str) -> None:
    print(f"[parallax.train] {msg}", flush=True)


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _resolve_dataset(spec: DatasetSpec, out_dir: Path) -> ReidSplits:
    if spec.format == "synthetic":
        from parallax.pipelines.training.synthetic import make_synthetic_market

        root = Path(spec.root) if spec.root else out_dir / f"synthetic_{spec.name}"
        make_synthetic_market(root, **spec.synthetic)
        return read_dataset("market1501", root, spec.name)
    root = discover_root(spec.format, spec.root, spec.name)
    if root is None:
        raise FileNotFoundError(
            f"dataset '{spec.name}' not found at '{spec.root}', and no {spec.format} folder was found under /kaggle/input or ./data. "
            "On Kaggle, attach the dataset in the notebook's Input panel; locally, set datasets[].root in the config."
        )
    kwargs: dict[str, Any] = {}
    if spec.format == "folder":
        kwargs["train_fraction"] = {"train": 1.0, "eval": 0.0, "both": 0.7}[spec.use]
    return read_dataset(spec.format, root, spec.name, **kwargs)


def _prepare(cfg: TrainConfig, out_dir: Path):
    splits: dict[str, ReidSplits] = {}
    records = []
    for spec in cfg.datasets:
        sp = _resolve_dataset(spec, out_dir)
        splits[spec.name] = sp
        fp = listing_fingerprint(sp.train + sp.query + sp.gallery)
        records.append({"name": spec.name, "format": spec.format, "use": spec.use, "root": sp.root, **fp, **sp.summary()})
        _log(f"dataset {spec.name}: {sp.summary()}")

    # Pool training identities across datasets, keyed by (dataset index, pid).
    pooled: list[tuple[int, Sample]] = []
    for di, spec in enumerate(cfg.train_datasets()):
        pooled.extend((di, s) for s in splits[spec.name].train)
    if not pooled:
        raise ValueError("no training images: add a dataset with use 'train' or 'both'")
    ids = sorted({(di, s.pid) for di, s in pooled})
    rng = random.Random(cfg.seed)
    shuffled = ids[:]
    rng.shuffle(shuffled)
    cal = cfg.calibration
    n_val = max(cal.min_val_identities, int(round(cal.val_identity_fraction * len(ids))))
    n_val = min(n_val, len(ids) - cfg.P)
    if n_val < 2:
        raise ValueError(
            f"only {len(ids)} training identities: cannot hold out at least 2 for calibration and keep P={cfg.P} for training"
        )
    val_ids = set(shuffled[:n_val])
    train_ids = sorted(set(ids) - val_ids)
    label_of = {k: i for i, k in enumerate(train_ids)}

    train_samples, train_labels, val_samples = [], [], []
    for di, s in pooled:
        key = (di, s.pid)
        if key in val_ids:
            # Distinct integer codes per dataset, so ids and cameras of two datasets never collide.
            val_samples.append(Sample(s.path, di * 1_000_000 + s.pid, di * 1_000 + s.camid))
        else:
            train_samples.append(s)
            train_labels.append(label_of[key])
    eval_splits = [splits[spec.name] for spec in cfg.eval_datasets()]
    return train_samples, train_labels, val_samples, eval_splits, records, len(train_ids)


def _lr_lambda(total: int, warmup: int, warmup_factor: float, floor: float = 0.01):
    def f(step: int) -> float:
        if warmup > 0 and step < warmup:
            return warmup_factor + (1.0 - warmup_factor) * step / warmup
        progress = (step - warmup) / max(1, total - warmup)
        return floor + (1.0 - floor) * 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))

    return f


def train_reid_appearance(cfg: TrainConfig) -> TrainResult:
    t0 = time.time()
    _seed_everything(cfg.seed)
    out_dir = cfg.resolved_output_dir()
    out_dir.mkdir(parents=True, exist_ok=True)
    run_id = f"train-{time.strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:6]}"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = bool(cfg.amp and device.type == "cuda")
    workers = 0 if device.type == "cpu" and cfg.smoke else cfg.num_workers
    _log(f"run {run_id} on {device}, config hash {cfg.config_hash}, smoke={cfg.smoke}, output {out_dir}")

    train_samples, train_labels, val_samples, eval_splits, records, num_classes = _prepare(cfg, out_dir)
    _log(f"training images {len(train_samples)} over {num_classes} identities; calibration split {len(val_samples)} images")

    mean, std = preprocess_stats(cfg.backbone)
    tf_train = build_transforms(cfg.input_size, mean, std, train=True)
    tf_eval = build_transforms(cfg.input_size, mean, std, train=False)

    clip_model = load_clip(cfg.backbone, cfg.backbone_weights) if cfg.prompt_stage else None
    model = build_model(cfg.backbone, cfg.input_size, cfg.embedding_dim, num_classes, cfg.backbone_weights, clip_model=clip_model).to(device)
    text_feats, stage1 = None, None
    if clip_model is not None:
        text_feats, stage1 = _stage_one(cfg, clip_model, model, train_samples, train_labels, num_classes, tf_eval, device, workers, use_amp)
        del clip_model
    head_ids = {id(p) for p in model.head_parameters()}
    backbone_params = [p for p in model.parameters() if p.requires_grad and id(p) not in head_ids]
    optim = torch.optim.Adam(
        [
            {"params": backbone_params, "lr": cfg.lr},
            {"params": model.head_parameters(), "lr": cfg.lr * cfg.head_lr_mult},
        ],
        weight_decay=cfg.weight_decay,
    )

    sampler = PKBatchSampler(train_labels, cfg.P, cfg.K, seed=cfg.seed)
    steps = cfg.effective_steps_per_epoch(len(sampler))
    sampler.limit(steps)
    epochs = cfg.effective_epochs()
    total_steps = epochs * steps
    warmup = min(cfg.warmup_epochs * steps, max(0, total_steps - 1))
    sched = torch.optim.lr_scheduler.LambdaLR(optim, _lr_lambda(total_steps, warmup, cfg.warmup_factor))
    loader = DataLoader(
        ImageDataset(train_samples, train_labels, tf_train),
        batch_sampler=sampler,
        num_workers=workers,
        pin_memory=device.type == "cuda",
        persistent_workers=workers > 0,
    )
    ce, tri = id_loss(cfg.label_smoothing), BatchHardTripletLoss(cfg.triplet_margin)
    scaler = _grad_scaler(use_amp)

    history: list[dict[str, float]] = []
    step = 0
    t_train = time.time()
    for epoch in range(epochs):
        model.train()
        sampler.set_epoch(epoch)
        sums = {"loss": 0.0, "id": 0.0, "tri": 0.0, "i2t": 0.0, "acc": 0.0}
        n = 0
        for x, y, _ in loader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            with torch.autocast(device.type, dtype=torch.float16, enabled=use_amp):
                feat, logits = model(x)
            l_id = ce(logits.float(), y)
            l_tri = tri(feat, y)
            loss = cfg.id_loss_weight * l_id + cfg.triplet_loss_weight * l_tri
            if text_feats is not None:
                # Stage two's image to text loss: each image's projected feature scored against every
                # identity's fixed text feature, as CLIP-ReID does (unnormalised, label-smoothed).
                l_i2t = ce(feat.float() @ text_feats.T, y)
                loss = loss + cfg.i2t_loss_weight * l_i2t
                sums["i2t"] += float(l_i2t.detach())
            optim.zero_grad(set_to_none=True)
            if scaler is not None:
                scaler.scale(loss).backward()
                scaler.step(optim)
                scaler.update()
            else:
                loss.backward()
                optim.step()
            sched.step()
            step += 1
            n += 1
            sums["loss"] += float(loss.detach())
            sums["id"] += float(l_id.detach())
            sums["tri"] += float(l_tri.detach())
            sums["acc"] += float((logits.argmax(1) == y).float().mean())
        avg = {k: v / max(1, n) for k, v in sums.items()}
        avg["epoch"] = epoch + 1
        avg["lr"] = optim.param_groups[0]["lr"]
        history.append(avg)
        i2t = f", i2t {avg['i2t']:.4f}" if text_feats is not None else ""
        _log(f"epoch {epoch + 1}/{epochs} steps {n} loss {avg['loss']:.4f} (id {avg['id']:.4f}, triplet {avg['tri']:.4f}{i2t}) batch acc {avg['acc']:.3f} lr {avg['lr']:.2e}")
        if cfg.eval_every and (epoch + 1) % cfg.eval_every == 0 and epoch + 1 < epochs:
            _evaluate(cfg, model, eval_splits, tf_eval, device, workers, use_amp)
    train_seconds = time.time() - t_train
    torch.save({"state_dict": model.state_dict(), "num_classes": num_classes, "config": cfg.model_dump(mode="json")}, out_dir / "checkpoint.pt")

    t_eval = time.time()
    metrics = _evaluate(cfg, model, eval_splits, tf_eval, device, workers, use_amp)
    eval_seconds = time.time() - t_eval

    t_cal = time.time()
    val_feats = extract_features(model, val_samples, tf_eval, device, cfg.eval_batch_size, workers, use_amp)
    cal = cfg.calibration
    calibration = calibrate(
        val_feats,
        [s.pid for s in val_samples],
        [s.camid for s in val_samples],
        reject_rule=cal.reject_rule,
        target_rate=cal.target_rate,
        margin_percentile=cal.margin_percentile,
        camera_norm_lambda=cal.camera_norm_lambda,
        max_impostor_pairs=cal.max_impostor_pairs,
        seed=cfg.seed,
    )
    cal_seconds = time.time() - t_cal
    _log(
        "calibration: tau_accept {tau_accept:.4f} (FAR {far_at_accept:.4f}, FRR {frr_at_accept:.4f}), "
        "tau_reject {tau_reject:.4f} (FAR {far_at_reject:.4f}, FRR {frr_at_reject:.4f}), margin {margin_ambiguous:.4f}, EER {eer:.4f}".format(**calibration)
    )

    t_exp = time.time()
    onnx_path = export_onnx(model, out_dir / "reid.onnx", cfg.input_size, cfg.onnx_opset)
    real = None
    if val_samples:
        real = np.stack([tf_eval(_open(s.path)).numpy() for s in val_samples[:4]])
    parity = onnx_parity(model, onnx_path, cfg.input_size, seed=cfg.seed, real_batch=real)
    _log(f"ONNX parity: max abs diff {parity['max_abs_diff']:.2e}, min cosine {parity['min_cosine']:.6f}")
    if parity["max_abs_diff"] > cfg.onnx_parity_tolerance:
        raise RuntimeError(
            f"ONNX output differs from torch by {parity['max_abs_diff']:.3e}, above the tolerance {cfg.onnx_parity_tolerance}. "
            "The bundle was not written. Check for layers that behave differently in eval mode or unsupported operators."
        )

    prov = platform_info()
    training = {
        "datasets": records,
        "config_hash": cfg.config_hash,
        "config": cfg.model_dump(mode="json"),
        "git_commit": git_commit(),
        "platform": prov.get("platform"),
        "hardware": prov.get("hardware"),
        "torch": prov.get("torch"),
        "python": prov.get("python"),
        "notebook": cfg.notebook,
        "run_id": run_id,
        "backbone": cfg.backbone,
        "epochs": epochs,
        "steps": step,
        "smoke": cfg.smoke,
        "final_loss": history[-1]["loss"] if history else None,
        "train_seconds": round(train_seconds, 2),
        "onnx_parity": parity,
        "stage_one": stage1,
    }
    bundle_dir = out_dir / "bundle"
    bundle_zip = export_bundle(
        out_dir=bundle_dir,
        module="reid",
        component="appearance",
        name=cfg.name,
        version=cfg.version,
        files={"model.onnx": onnx_path},
        framework="onnx",
        io={"input": "images", "output": "embeddings", "embedding_dim": cfg.embedding_dim},
        preprocess={"input_size": list(cfg.input_size), "mean": list(mean), "std": list(std), "color": "RGB", "interpolation": "bilinear"},
        metrics=metrics,
        calibration=calibration,
        training=training,
        licence=cfg.licence or DEFAULT_LICENCE,
        intended_use=cfg.intended_use or "Cross-camera person re-identification from pedestrian crops on a single campus site.",
        limitations=cfg.limitations
        or "Appearance only: clothing changes break matches. Thresholds were fitted on public benchmark identities and should be re-checked on site footage.",
    )
    export_seconds = time.time() - t_exp
    manifest = json.loads((bundle_dir / "manifest.json").read_text())
    _log(f"bundle written: {bundle_zip} (version {manifest['version']})")

    result = TrainResult(
        run_id=run_id,
        module="reid",
        component="appearance",
        bundle_path=str(bundle_zip),
        bundle_dir=str(bundle_dir),
        version=manifest["version"],
        config_hash=cfg.config_hash,
        metrics=metrics,
        calibration=calibration,
        training={k: v for k, v in training.items() if k != "config"} | {"history": history},
        timings={
            "train_seconds": round(train_seconds, 2),
            "eval_seconds": round(eval_seconds, 2),
            "calibration_seconds": round(cal_seconds, 2),
            "export_seconds": round(export_seconds, 2),
            "total_seconds": round(time.time() - t0, 2),
        },
    )
    if not cfg.keep_intermediate:
        # The zip holds everything the platform needs; the rest would only bloat a Kaggle download.
        import shutil

        for p in (onnx_path, out_dir / "checkpoint.pt"):
            p.unlink(missing_ok=True)
        shutil.rmtree(bundle_dir, ignore_errors=True)
        result.bundle_dir = ""
    result.write(out_dir / "summary.json")
    return result


def _stage_one(cfg: TrainConfig, clip_model, model, samples, labels, num_classes: int, tf_eval, device, workers: int, use_amp: bool):
    """CLIP-ReID stage one. Returns every identity's fixed text feature and a record of the stage."""
    from parallax.pipelines.training.reid.prompt import PromptLearner, TextTower, class_text_features, supcon

    t0 = time.time()
    if model.backbone.out_dim != cfg.embedding_dim:
        raise ValueError(
            f"prompt_stage needs embedding_dim equal to the CLIP feature size ({model.backbone.out_dim}), not {cfg.embedding_dim}: "
            "the image to text loss compares the image feature with the text feature directly"
        )
    # Both towers are frozen in stage one, so each image's feature is computed once.
    loader = DataLoader(ImageDataset(samples, labels, tf_eval), batch_size=cfg.eval_batch_size, shuffle=False, num_workers=workers)
    feats, ys = [], []
    model.eval()
    with torch.no_grad():
        for x, y, _ in loader:
            with torch.autocast(device.type, dtype=torch.float16, enabled=use_amp):
                feats.append(model.proj(model.backbone(x.to(device))).float())
            ys.append(y.to(device))
    img, lab = torch.cat(feats), torch.cat(ys)
    _log(f"stage one: {len(img)} image features cached in {time.time() - t0:.1f} s")

    text = TextTower(clip_model).to(device)
    learner = PromptLearner(clip_model, num_classes, cfg.prompt_ctx_tokens).to(device)
    optim = torch.optim.Adam(learner.parameters(), lr=cfg.stage1_lr, weight_decay=cfg.weight_decay)
    bs = cfg.stage1_batch_size
    steps = cfg.effective_steps_per_epoch(math.ceil(len(img) / bs))
    epochs = cfg.effective_stage1_epochs()
    total = epochs * steps
    sched = torch.optim.lr_scheduler.LambdaLR(optim, _lr_lambda(total, min(cfg.stage1_warmup_epochs * steps, max(0, total - 1)), 0.01))
    gen = torch.Generator(device="cpu").manual_seed(cfg.seed)
    history = []
    for epoch in range(epochs):
        order = torch.randperm(len(img), generator=gen).to(device)
        total_loss, n = 0.0, 0
        for i in range(steps):
            idx = order[i * bs : (i + 1) * bs]
            if len(idx) == 0:
                break
            f, y = img[idx], lab[idx]
            with torch.autocast(device.type, dtype=torch.float16, enabled=use_amp):
                t = text(*learner(y))
            loss = supcon(f, t, y, y) + supcon(t, f, y, y)
            optim.zero_grad(set_to_none=True)
            loss.backward()
            optim.step()
            sched.step()
            total_loss += float(loss.detach())
            n += 1
        history.append(round(total_loss / max(1, n), 4))
        if epoch == 0 or (epoch + 1) % 10 == 0 or epoch + 1 == epochs:
            _log(f"stage one epoch {epoch + 1}/{epochs} loss {history[-1]:.4f}")
    learner.eval()
    text_feats = class_text_features(learner, text, num_classes, device)
    del text, learner, img
    seconds = time.time() - t0
    _log(f"stage one done in {seconds:.1f} s: {num_classes} identity text features")
    return text_feats, {"epochs": epochs, "steps": total, "first_loss": history[0] if history else None, "final_loss": history[-1] if history else None, "seconds": round(seconds, 2), "ctx_tokens": cfg.prompt_ctx_tokens}


def _open(path: str):
    from PIL import Image

    return Image.open(path).convert("RGB")


def _grad_scaler(enabled: bool):
    if not enabled:
        return None
    if hasattr(torch, "amp") and hasattr(torch.amp, "GradScaler"):
        return torch.amp.GradScaler("cuda")
    return torch.cuda.amp.GradScaler()


def _evaluate(cfg: TrainConfig, model, eval_splits: list[ReidSplits], tf_eval, device, workers: int, use_amp: bool) -> dict[str, Any]:
    metrics: dict[str, Any] = {}
    for sp in eval_splits:
        q, g = sp.query, sp.gallery
        if cfg.smoke:
            # Keep every gallery image of the sampled queries' identities plus some distractors. A
            # plain prefix of the gallery is useless on Market-1501, whose sorted gallery begins
            # with thousands of junk and distractor images, so no query would have a match.
            q = q[:200]
            pids = {s.pid for s in q}
            g = [s for s in g if s.pid in pids] + [s for s in g if s.pid not in pids][:1000]
        if not q or not g:
            _log(f"dataset {sp.name} has no query or gallery images, skipped in evaluation")
            continue
        qf = extract_features(model, q, tf_eval, device, cfg.eval_batch_size, workers, use_amp)
        gf = extract_features(model, g, tf_eval, device, cfg.eval_batch_size, workers, use_amp)
        m = rank_metrics(qf, gf, [s.pid for s in q], [s.pid for s in g], [s.camid for s in q], [s.camid for s in g], ranks=(1, 5, 10))
        metrics[sp.name] = m
        _log(f"eval {sp.name}: rank1 {m['rank1']:.4f} rank5 {m['rank5']:.4f} mAP {m['mAP']:.4f} ({m['num_query_evaluated']} queries)")
    return metrics
