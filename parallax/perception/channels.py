"""Extra per-person channels stored in a perception cache next to appearance.

A channel looks at the crops of some of the people in a frame and returns one record per person:
a vector, and for the face channel a box and a score as well. Channels run on a cadence per track
(``every_s``), not on every frame, because their consumers need a few looks per person rather than
one per frame, and a vector on every sampled frame would make a day of footage too large for a
laptop to load.

- ``siglip``: SigLIP 2 image embedding of the whole person crop (Apache 2.0), the shared image
  embedding of the architecture, for Module 3 search and open-set descriptions.
- ``face``: the face in the upper part of the person crop, found with YuNet (MIT) and embedded
  with SFace (Apache 2.0), both from the OpenCV model zoo. Face recognition is one channel of
  Module 2 (team decision of 6 December 2026); identities stay pseudonymous. Small or turned away
  faces give no record, which is the usual case on outdoor cameras.

Both run on public data on Kaggle. They never run on campus data outside the lab workstation,
because a cache is built where its footage is allowed to be.
"""

from __future__ import annotations

import urllib.request
from pathlib import Path
from typing import Any, Optional, Protocol

import cv2
import numpy as np

SIGLIP_MODEL = "google/siglip2-base-patch16-224"
ZOO = "https://github.com/opencv/opencv_zoo/raw/main/models"
YUNET = f"{ZOO}/face_detection_yunet/face_detection_yunet_2023mar.onnx"
SFACE = f"{ZOO}/face_recognition_sface/face_recognition_sface_2021dec.onnx"


class Channel(Protocol):
    name: str
    every_s: float
    model: str

    def __call__(self, image: np.ndarray, boxes: list[list[float]]) -> list[Optional[dict[str, Any]]]:
        """One record per box (None when the channel finds nothing for that person)."""


def _clip(image: np.ndarray, box: list[float]) -> np.ndarray:
    h, w = image.shape[:2]
    x1, y1, x2, y2 = (int(round(v)) for v in box)
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(w, max(x1 + 1, x2)), min(h, max(y1 + 1, y2))
    return image[y1:y2, x1:x2]


def _unit(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, np.float32)
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)


class SigLIPChannel:
    name = "siglip"

    def __init__(self, model_id: str = SIGLIP_MODEL, device: str = "cuda", every_s: float = 1.0, batch: int = 64):
        import torch
        from transformers import AutoModel, AutoProcessor

        self.torch = torch
        self.device = device if (device != "cuda" or torch.cuda.is_available()) else "cpu"
        self.model_id = model_id
        self.model = model_id
        self.every_s = every_s
        self.batch = batch
        self.processor = AutoProcessor.from_pretrained(model_id)
        self.net = AutoModel.from_pretrained(model_id).to(self.device).eval()
        if self.device == "cuda":
            self.net = self.net.half()

    def __call__(self, image: np.ndarray, boxes: list[list[float]]) -> list[Optional[dict[str, Any]]]:
        crops = [cv2.cvtColor(_clip(image, b), cv2.COLOR_BGR2RGB) for b in boxes]
        out: list[Optional[dict[str, Any]]] = []
        for i in range(0, len(crops), self.batch):
            inputs = self.processor(images=crops[i:i + self.batch], return_tensors="pt").to(self.device)
            if self.device == "cuda":
                inputs["pixel_values"] = inputs["pixel_values"].half()
            with self.torch.no_grad():
                feats = self.net.get_image_features(**inputs)
            out.extend({"vec": v} for v in _unit(image_features(feats)))
        return out


def image_features(out: Any) -> np.ndarray:
    """The image vectors from ``get_image_features``: a tensor in older transformers releases, an
    output object carrying ``pooler_output`` in newer ones."""
    t = out if hasattr(out, "float") else getattr(out, "pooler_output", None)
    if t is None:
        raise RuntimeError(f"get_image_features returned {type(out).__name__} without pooler_output")
    return t.float().cpu().numpy()


def fetch(url: str, models_dir: Path) -> Path:
    """Download a model file once into ``models_dir``."""
    dest = Path(models_dir) / url.rsplit("/", 1)[1]
    if not dest.exists():
        dest.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(url, dest)
    if dest.stat().st_size < 50_000:
        raise RuntimeError(f"{dest} is too small to be a model; the download returned something else")
    return dest


class FaceChannel:
    name = "face"

    def __init__(self, detector: Path, recognizer: Path, every_s: float = 1.0, min_face_px: int = 20,
                 score_threshold: float = 0.7, upper_share: float = 0.45, upscale_to: int = 160):
        self.model = f"yunet:{Path(detector).name}+sface:{Path(recognizer).name}"
        self.every_s = every_s
        self.min_face_px = min_face_px
        self.upper_share = upper_share
        self.upscale_to = upscale_to
        self.detector = cv2.FaceDetectorYN.create(str(detector), "", (320, 320), score_threshold, 0.3, 50)
        self.recognizer = cv2.FaceRecognizerSF.create(str(recognizer), "")

    def __call__(self, image: np.ndarray, boxes: list[list[float]]) -> list[Optional[dict[str, Any]]]:
        out: list[Optional[dict[str, Any]]] = []
        for b in boxes:
            x1, y1, x2, y2 = b
            head = [x1, y1, x2, y1 + (y2 - y1) * self.upper_share]
            crop = _clip(image, head)
            h, w = crop.shape[:2]
            if min(h, w) < 8:
                out.append(None)
                continue
            # Faces on surveillance cameras are small: the head region is enlarged so YuNet, whose
            # smallest anchor is about 10 pixels, can see them. Boxes are mapped back to the frame.
            scale = max(1.0, self.upscale_to / w)
            if scale > 1.0:
                crop = cv2.resize(crop, (int(round(w * scale)), int(round(h * scale))), interpolation=cv2.INTER_CUBIC)
            self.detector.setInputSize((crop.shape[1], crop.shape[0]))
            _, faces = self.detector.detect(crop)
            if faces is None or not len(faces):
                out.append(None)
                continue
            f = max(faces, key=lambda r: r[-1])
            fw = f[2] / scale
            if fw < self.min_face_px:
                out.append(None)
                continue
            aligned = self.recognizer.alignCrop(crop, f)
            vec = _unit(self.recognizer.feature(aligned).reshape(-1))
            ox, oy = max(0.0, x1), max(0.0, y1)
            box = [ox + f[0] / scale, oy + f[1] / scale, ox + (f[0] + f[2]) / scale, oy + (f[1] + f[3]) / scale]
            out.append({"vec": vec, "bbox": [round(float(v), 1) for v in box], "score": round(float(f[-1]), 4)})
        return out


def build_channels(names: list[str], models_dir: str | Path = "models/channels", device: str = "cuda", every_s: float = 1.0) -> list[Channel]:
    chans: list[Channel] = []
    for n in names:
        if n == "siglip":
            chans.append(SigLIPChannel(device=device, every_s=every_s))
        elif n == "face":
            chans.append(FaceChannel(fetch(YUNET, Path(models_dir)), fetch(SFACE, Path(models_dir)), every_s=every_s))
        else:
            raise ValueError(f"unknown perception cache channel: {n} (siglip | face)")
    return chans


def pack(records: list[Optional[dict[str, Any]]], rows: list[int]) -> Optional[dict[str, Any]]:
    """The records of one channel on one frame, in compact form: the person rows that have one,
    their vectors as float16, and boxes and scores when the channel gives them."""
    keep = [(r, rec) for r, rec in zip(rows, records) if rec is not None]
    if not keep:
        return None
    packed: dict[str, Any] = {"rows": [r for r, _ in keep], "vecs": np.stack([rec["vec"] for _, rec in keep]).astype(np.float16)}
    if "bbox" in keep[0][1]:
        packed["boxes"] = [rec["bbox"] for _, rec in keep]
        packed["scores"] = [rec["score"] for _, rec in keep]
    return packed


def run_channels(channels: list[Channel], camera_id: str, ts: float, track_ids: list[int], boxes: list[list[float]],
                 image: np.ndarray, last_look: dict[tuple[str, str, int], float]) -> dict[str, dict[str, Any]]:
    """Every channel's packed record for this frame, keyed by channel name.

    A channel looks at a track only once every ``every_s`` seconds, tracked per (channel, camera,
    track id) in ``last_look``, which the caller keeps across frames; a track with no look yet
    is always included. Shared by a full ``build_cache`` run and a quick windowed one, so both
    build a cache a channel can be measured on, not only the one Kaggle happens to run.
    """
    out: dict[str, dict[str, Any]] = {}
    for ch in channels:
        rows = []
        for r, tid in enumerate(track_ids):
            key = (ch.name, camera_id, tid)
            if key not in last_look or ts - last_look[key] >= ch.every_s:
                last_look[key] = ts
                rows.append(r)
        packed = pack(ch(image, [boxes[r] for r in rows]), rows) if rows else None
        if packed is not None:
            out[ch.name] = packed
    return out
