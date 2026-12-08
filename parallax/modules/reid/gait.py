"""The gait channel of Module 2.

Gait comes from pose keypoints rather than pixels, so it survives a change of clothes. The
production encoder is SkeletonGait exported to ONNX as a ``reid/gait`` bundle (licence tag
``research``, because OpenGait is academic use only; the product build refuses it at load time, so
a product site runs the heuristic by not promoting one). ``build_gait`` loads the promoted bundle when there is one, with no other code change.
Until a bundle is promoted, ``HeuristicGait`` computes a small, interpretable descriptor from COCO-17 keypoints:
body proportions, stride frequency, stride amplitude and arm swing, all normalised by body height.
It is view dependent and much weaker than a learned model on real footage; it is a baseline that
keeps the two-channel design testable end to end.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Optional

import numpy as np

from parallax.core.onnx import onnx_providers

# COCO-17 indices.
NOSE, LSH, RSH, LWR, RWR, LHIP, RHIP, LKNE, RKNE, LANK, RANK = 0, 5, 6, 9, 10, 11, 12, 13, 14, 15, 16


class GaitEncoder:
    name = "none"
    kind = "none"
    # True when raw scores need a site calibration before they can be fused with appearance.
    calibratable = False

    def encode(self, kps: list[np.ndarray], fps: float) -> Optional[np.ndarray]:
        return None

    def similarity(self, a: np.ndarray, b: np.ndarray) -> float:
        return 0.0

    def raw_similarity(self, a: np.ndarray, b: np.ndarray) -> float:
        return self.similarity(a, b)

    def set_calibration(self, centre: float, scale: float) -> None:
        pass


def walking_mask(seq: np.ndarray, min_shift: float = 0.004) -> np.ndarray:
    """True for frames where the hip centre moves, relative to body height."""
    hip = (seq[:, LHIP, :2] + seq[:, RHIP, :2]) / 2
    height = np.maximum(1.0, np.median((seq[:, LANK, 1] + seq[:, RANK, 1]) / 2 - seq[:, NOSE, 1]))
    move = np.zeros(len(seq), bool)
    if len(seq) > 1:
        d = np.linalg.norm(np.diff(hip, axis=0), axis=1) / height
        move[1:] = d > min_shift
        move[0] = move[1]
    upright = (seq[:, LANK, 1] + seq[:, RANK, 1]) / 2 - seq[:, NOSE, 1] > 0.6 * height
    return move & upright


def _dominant_freq(x: np.ndarray, fps: float) -> float:
    x = x - x.mean()
    if np.allclose(x, 0) or len(x) < 6:
        return 0.0
    n = 1 << int(np.ceil(np.log2(len(x) * 8)))
    spec = np.abs(np.fft.rfft(x * np.hanning(len(x)), n))
    freqs = np.fft.rfftfreq(n, 1.0 / fps)
    band = (freqs > 0.3) & (freqs < min(3.0, fps / 2))
    if not band.any():
        return 0.0
    i = np.argmax(np.where(band, spec, 0))
    return float(freqs[i])


class HeuristicGait(GaitEncoder):
    name = "heuristic-gait"
    kind = "heuristic"
    # Scale of each feature, used to turn feature differences into a similarity in [0, 1].
    SIGMA = np.array([0.025, 0.035, 0.12, 0.04, 0.05, 0.03], np.float32)

    def encode(self, kps: list[np.ndarray], fps: float) -> Optional[np.ndarray]:
        seq = np.stack([k for k in kps if k is not None]) if any(k is not None for k in kps) else None
        if seq is None or len(seq) < 6:
            return None
        walk = walking_mask(seq)
        if walk.sum() < 6:
            return None
        s = seq[walk]
        height = np.median((s[:, LANK, 1] + s[:, RANK, 1]) / 2 - s[:, NOSE, 1])
        if height <= 1:
            return None
        hip_y = (s[:, LHIP, 1] + s[:, RHIP, 1]) / 2
        ank_y = (s[:, LANK, 1] + s[:, RANK, 1]) / 2
        sh_y = (s[:, LSH, 1] + s[:, RSH, 1]) / 2
        leg = np.median(ank_y - hip_y) / height
        torso = np.median(hip_y - sh_y) / height
        sep = (s[:, LANK, 0] - s[:, RANK, 0]) / height
        stride_freq = _dominant_freq(sep, fps) / 2.0  # two foot crossings per gait cycle
        stride_amp = float(np.std(sep))
        arm = (s[:, LWR, 0] - (s[:, LHIP, 0] + s[:, RHIP, 0]) / 2) / height
        arm_amp = float(np.std(arm))
        shoulder = float(np.median(np.abs(s[:, LSH, 0] - s[:, RSH, 0])) / height)
        return np.array([leg, torso, stride_freq, stride_amp, arm_amp, shoulder], np.float32)

    def similarity(self, a: np.ndarray, b: np.ndarray) -> float:
        z = (a - b) / self.SIGMA
        return float(np.exp(-0.5 * np.mean(z * z)))


class GaitMemo:
    """Gait vectors computed earlier, keyed by the exact model input.

    SkeletonGait takes about four seconds per sequence on a laptop CPU and a few milliseconds on a
    GPU. A replay on a Kaggle GPU records every vector it computes here, and a later replay of the
    same site on the laptop reads them back. The key is a hash of the resampled keypoint sequence
    and the frame rate, so a hit returns exactly what the model gave for that input, and an input
    the memo has not seen is computed as usual. A memo made with another gait model is ignored.
    """

    def __init__(self, path: Optional[str | Path] = None, model: str = "", record: bool = False):
        self.path = Path(path) if path else None
        self.model = model
        self.record = record
        self.vecs: dict[str, np.ndarray] = {}
        self.hits = 0
        self.misses = 0
        self.ignored_reason: Optional[str] = None
        if self.path is not None and self.path.is_file():
            data = np.load(self.path, allow_pickle=False)
            stored = str(data["model"]) if "model" in data else ""
            if stored != model:
                self.ignored_reason = f"the memo was made with {stored or 'an unnamed model'}, not {model}"
            else:
                self.vecs = dict(zip((str(k) for k in data["keys"]), data["vecs"].astype(np.float32)))

    @staticmethod
    def key(seq: np.ndarray, fps: float) -> str:
        h = hashlib.sha1(np.ascontiguousarray(seq, np.float32).tobytes())
        h.update(f"{float(fps):.4f}".encode())
        return h.hexdigest()[:24]

    def get(self, key: str) -> Optional[np.ndarray]:
        v = self.vecs.get(key)
        if v is None:
            self.misses += 1
        else:
            self.hits += 1
        return v

    def put(self, key: str, vec: np.ndarray) -> None:
        if self.record:
            self.vecs[key] = np.asarray(vec, np.float32)

    def save(self, path: Optional[str | Path] = None) -> Path:
        out = Path(path or self.path)
        out.parent.mkdir(parents=True, exist_ok=True)
        keys = sorted(self.vecs)
        vecs = np.stack([self.vecs[k] for k in keys]) if keys else np.zeros((0, 0), np.float32)
        tmp = out.with_name(out.stem + ".part.npz")
        np.savez_compressed(tmp, keys=np.array(keys), vecs=vecs.astype(np.float32), model=np.array(self.model))
        tmp.replace(out)
        return out

    def stats(self) -> dict[str, Any]:
        return {"entries": len(self.vecs), "hits": self.hits, "misses": self.misses, "ignored": self.ignored_reason}


class OnnxGait(GaitEncoder):
    """A ``reid/gait`` bundle, for example SkeletonGait exported to ONNX.

    A bundle may ship its own ``preprocess.py`` (named by ``io.preprocess``) with
    ``prepare(keypoints [T, 17, 3] in pixels, fps) -> model input``, so a model's input recipe,
    such as SkeletonGait's skeleton maps, travels with its weights. Without one, the model gets
    the keypoints centred on the hips and scaled by body height, shape ``[1, T, 17, 3]``.
    """

    kind = "onnx"
    calibratable = True

    def __init__(self, bundle_dir: str | Path):
        self.centre: Optional[float] = None
        self.scale = 1.0
        import onnxruntime as ort

        bundle_dir = Path(bundle_dir)
        m = json.loads((bundle_dir / "manifest.json").read_text())
        f = next(k for k in m["files"] if k.endswith(".onnx"))
        self.sess = ort.InferenceSession(str(bundle_dir / f), providers=onnx_providers())
        io = m.get("io", {})
        self.seq_len = int(io.get("sequence_length", 30))
        self.input_name = io.get("input") or self.sess.get_inputs()[0].name
        self.name = f"onnx:{m.get('name')}@{m.get('version')}"
        # Reference keypoint statistics of the data the model was trained on, if the bundle ships
        # them, so that a shift in the pose estimator can be reported (see keypoint_shift.py).
        self.reference_stats: Optional[dict] = None
        ref = bundle_dir / io.get("keypoint_stats", "keypoint_stats.json")
        if ref.exists():
            self.reference_stats = json.loads(ref.read_text())
        self.memo: Optional[GaitMemo] = None
        self.prepare = None
        prep = bundle_dir / io.get("preprocess", "preprocess.py")
        if prep.exists():
            import importlib.util

            spec = importlib.util.spec_from_file_location("bundle_gait_preprocess", prep)
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)  # type: ignore[union-attr]
            self.prepare = mod.prepare

    def keypoint_shift(self, sequences: list[np.ndarray]) -> Optional[dict]:
        """How far this site's keypoints sit from the training keypoints, or None without a reference."""
        if self.reference_stats is None:
            return None
        from parallax.modules.reid.keypoint_shift import shift_report

        return shift_report(self.reference_stats, sequences)

    def encode(self, kps: list[np.ndarray], fps: float) -> Optional[np.ndarray]:
        seq = [k for k in kps if k is not None]
        if len(seq) < self.seq_len // 2:
            return None
        s = np.stack(seq).astype(np.float32)
        idx = np.linspace(0, len(s) - 1, self.seq_len).round().astype(int)
        s = s[idx]
        key = None
        if self.memo is not None:
            key = GaitMemo.key(s, fps)
            hit = self.memo.get(key)
            if hit is not None:
                return hit
        if self.prepare is not None:
            x = np.ascontiguousarray(self.prepare(s, fps), np.float32)
        else:
            centre = (s[:, LHIP, :2] + s[:, RHIP, :2]) / 2
            height = np.maximum(1.0, np.median(s[:, LANK, 1] - s[:, NOSE, 1]))
            s[:, :, :2] = (s[:, :, :2] - centre[:, None, :]) / height
            x = s[None]
        out = self.sess.run(None, {self.input_name: x})[0][0]
        vec = (out / (np.linalg.norm(out) + 1e-8)).astype(np.float32)
        if key is not None:
            self.memo.put(key, vec)
        return vec

    def raw_similarity(self, a: np.ndarray, b: np.ndarray) -> float:
        # Identity signatures are running means of unit vectors, so they are not unit length.
        return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-8))

    def set_calibration(self, centre: float, scale: float) -> None:
        self.centre, self.scale = float(centre), max(float(scale), 1e-4)

    def similarity(self, a: np.ndarray, b: np.ndarray) -> float:
        # A learned encoder's cosines can sit in a narrow band (strangers near 0.97, the same
        # person near 0.99), which the gallery would read as near-certain matches. After site
        # calibration the cosine is mapped through a logistic centred on the equal error rate
        # threshold, so a typical genuine pair scores near 0.9 and a typical impostor near 0.1.
        c = self.raw_similarity(a, b)
        if self.centre is None:
            return float((c + 1) / 2)
        return float(1.0 / (1.0 + np.exp(-(c - self.centre) / self.scale)))


def build_gait(bundle_dir: Optional[Path]) -> GaitEncoder:
    if bundle_dir is not None:
        return OnnxGait(bundle_dir)
    return HeuristicGait()
