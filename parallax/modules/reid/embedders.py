"""Appearance embedders for Module 2.

``OnnxAppearanceEmbedder`` runs the fine-tuned CLIP-ReID bundle produced by the training pipeline.
``HistogramEmbedder`` is a weight-free colour baseline used when no bundle is registered, so the
platform runs anywhere. It is deliberately weak across clothing changes, which is the failure the
gait channel exists to cover.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Optional

import cv2
import numpy as np


def l2n(x: np.ndarray, axis: int = -1) -> np.ndarray:
    return x / (np.linalg.norm(x, axis=axis, keepdims=True) + 1e-8)


class Embedder:
    name = "base"
    dim = 0
    calibration: dict[str, Any] = {}
    can_embed_images = True  # False for an embedder that only replays cached vectors

    def embed(self, crops: list[np.ndarray]) -> np.ndarray:  # pragma: no cover
        raise NotImplementedError


# Operating points measured on the synthetic demo footage for the histogram baseline. They are
# replaced by the calibration.json of a registered bundle as soon as one is promoted.
HISTOGRAM_CALIBRATION = {"tau_accept": 0.80, "tau_reject": 0.62, "margin_ambiguous": 0.03, "camera_norm_lambda": 0.4}


class HistogramEmbedder(Embedder):
    """Striped hue and saturation histograms over a foreground mask, Hellinger-normalised."""

    name = "histogram"

    def __init__(self, stripes: int = 6, h_bins: int = 12, s_bins: int = 4, v_bins: int = 4):
        self.stripes = stripes
        self.h_bins, self.s_bins, self.v_bins = h_bins, s_bins, v_bins
        self.dim = stripes * (h_bins * s_bins + v_bins)
        self.calibration = dict(HISTOGRAM_CALIBRATION)

    @staticmethod
    def foreground_mask(crop: np.ndarray) -> np.ndarray:
        h, w = crop.shape[:2]
        border = np.concatenate([crop[0], crop[-1], crop[:, 0], crop[:, -1]]).astype(np.float32)
        bg = np.median(border, axis=0)
        dist = np.linalg.norm(crop.astype(np.float32) - bg, axis=2)
        mask = (dist > 28).astype(np.uint8)
        if mask.mean() < 0.05:
            mask = np.zeros((h, w), np.uint8)
            cv2.ellipse(mask, (w // 2, h // 2), (int(w * 0.38), int(h * 0.48)), 0, 0, 360, 1, -1)
        return mask

    def _one(self, crop: np.ndarray) -> np.ndarray:
        crop = cv2.resize(crop, (64, 128), interpolation=cv2.INTER_LINEAR)
        mask = self.foreground_mask(crop)
        hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
        feats = []
        edges = np.linspace(0, 128, self.stripes + 1).astype(int)
        for i in range(self.stripes):
            sl = slice(edges[i], edges[i + 1])
            m = mask[sl]
            hs = cv2.calcHist([hsv[sl]], [0, 1], m, [self.h_bins, self.s_bins], [0, 180, 0, 256]).ravel()
            vv = cv2.calcHist([hsv[sl]], [2], m, [self.v_bins], [0, 256]).ravel()
            f = np.concatenate([hs, vv * 0.5])
            feats.append(f / (f.sum() + 1e-6))
        v = np.sqrt(np.concatenate(feats))
        return v.astype(np.float32)

    def embed(self, crops: list[np.ndarray]) -> np.ndarray:
        if not crops:
            return np.zeros((0, self.dim), np.float32)
        return l2n(np.stack([self._one(c) for c in crops]))


class OnnxAppearanceEmbedder(Embedder):
    """Runs a ``reid/appearance`` bundle exported by the training pipeline."""

    name = "onnx"

    def __init__(self, bundle_dir: str | Path, providers: Optional[list[str]] = None):
        import onnxruntime as ort

        bundle_dir = Path(bundle_dir)
        self.manifest = json.loads((bundle_dir / "manifest.json").read_text())
        cal_p = bundle_dir / "calibration.json"
        self.calibration = json.loads(cal_p.read_text()) if cal_p.exists() else {}
        model_file = next(k for k in self.manifest["files"] if k.endswith(".onnx"))
        avail = ort.get_available_providers()
        providers = providers or [p for p in ("CUDAExecutionProvider", "CPUExecutionProvider") if p in avail]
        self.sess = ort.InferenceSession(str(bundle_dir / model_file), providers=providers)
        io = self.manifest.get("io", {})
        self.input_name = io.get("input") or self.sess.get_inputs()[0].name
        self.output_name = io.get("output") or self.sess.get_outputs()[0].name
        self.dim = int(io.get("embedding_dim", self.sess.get_outputs()[0].shape[-1]))
        pre = self.manifest.get("preprocess", {})
        self.h, self.w = pre.get("input_size", [256, 128])
        self.mean = np.array(pre.get("mean", [0.481, 0.458, 0.408]), np.float32)
        self.std = np.array(pre.get("std", [0.269, 0.261, 0.276]), np.float32)
        self.rgb = pre.get("color", "RGB").upper() == "RGB"
        self.name = f"onnx:{self.manifest.get('name')}@{self.manifest.get('version')}"

    def embed(self, crops: list[np.ndarray]) -> np.ndarray:
        if not crops:
            return np.zeros((0, self.dim), np.float32)
        batch = []
        for c in crops:
            x = cv2.resize(c, (self.w, self.h), interpolation=cv2.INTER_LINEAR)
            if self.rgb:
                x = cv2.cvtColor(x, cv2.COLOR_BGR2RGB)
            x = (x.astype(np.float32) / 255.0 - self.mean) / self.std
            batch.append(x.transpose(2, 0, 1))
        out = self.sess.run([self.output_name], {self.input_name: np.stack(batch).astype(np.float32)})[0]
        return l2n(out.astype(np.float32))


def build_embedder(kind: str, bundle_dir: Optional[Path]) -> Embedder:
    if kind in ("auto", "bundle") and bundle_dir is not None:
        return OnnxAppearanceEmbedder(bundle_dir)
    if kind == "bundle":
        raise RuntimeError("reid.embedder is 'bundle' but no reid/appearance bundle is registered in production")
    return HistogramEmbedder()
