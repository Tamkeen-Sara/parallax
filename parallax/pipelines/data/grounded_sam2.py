"""The model side of the Grounded SAM 2 annotator.

``GroundedSAM2Annotator`` (in ``annotate.py``) owns the clip logic: chunking, keeping ids between
chunks and turning masks into MOT rows. This module owns the three model calls it needs, behind
one small interface, so that the logic can be tested with a fake and the real models are imported
only when they are used.

Setup on a GPU machine (Kaggle or the lab workstation), following the Grounded SAM 2 README:

    git clone https://github.com/IDEA-Research/Grounded-SAM-2 && cd Grounded-SAM-2
    pip install -e .                      # installs the sam2 package it vendors
    pip install transformers              # Grounding DINO is loaded from Hugging Face
    wget https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_large.pt

Status: implemented against the public APIs of those packages and unit tested with a fake
backend, but not yet verified on real weights unless a run report says so.
"""

from __future__ import annotations

import shutil
import tempfile
from pathlib import Path
from typing import Any, Iterator, Protocol

import numpy as np


class GroundedSAM2Backend(Protocol):
    """The three model calls the annotator needs."""

    def detect(self, image_bgr: np.ndarray, prompts: str, box_threshold: float, text_threshold: float) -> list[dict[str, Any]]:
        """Return ``[{"xyxy": (x1, y1, x2, y2), "label": str, "score": float}]`` for the prompted classes."""

    def segment(self, image_bgr: np.ndarray, boxes_xyxy: list[tuple[float, float, float, float]]) -> list[np.ndarray]:
        """Return one boolean (H, W) mask per box."""

    def propagate(self, frames_bgr: list[np.ndarray], init_masks: dict[int, np.ndarray]) -> Iterator[tuple[int, dict[int, np.ndarray]]]:
        """Propagate masks given on frame 0 through all frames; yield (frame index, {object id: boolean mask})."""


class RealGroundedSAM2Backend:
    """Grounding DINO (Hugging Face) for boxes, SAM 2.1 for masks and propagation."""

    def __init__(self, sam2_config: str, sam2_checkpoint: str, gdino_model: str = "IDEA-Research/grounding-dino-tiny", device: str = "cuda"):
        try:
            import torch
            from sam2.build_sam import build_sam2, build_sam2_video_predictor
            from sam2.sam2_image_predictor import SAM2ImagePredictor
            from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor
        except ImportError as e:
            raise RuntimeError(
                "Grounded SAM 2 needs torch, transformers and the sam2 package. Install Grounded-SAM-2 as described in "
                "parallax/pipelines/data/grounded_sam2.py, or use annotator: perception (CPU) or motion (no dependencies)."
            ) from e
        if not Path(sam2_checkpoint).is_file():
            raise FileNotFoundError(f"SAM 2 checkpoint not found at {sam2_checkpoint}; download sam2.1_hiera_large.pt and pass its path in params.sam2_checkpoint")
        if device.startswith("cuda") and not torch.cuda.is_available():
            raise RuntimeError("device is cuda but no GPU is available; run this on Kaggle or the lab workstation, or set params.device")
        self.torch = torch
        self.device = device
        self.processor = AutoProcessor.from_pretrained(gdino_model)
        self.gdino = AutoModelForZeroShotObjectDetection.from_pretrained(gdino_model).to(device).eval()
        self.image_predictor = SAM2ImagePredictor(build_sam2(sam2_config, sam2_checkpoint, device=device))
        self.video_predictor = build_sam2_video_predictor(sam2_config, sam2_checkpoint, device=device)

    def _autocast(self):
        if self.device.startswith("cuda"):
            return self.torch.autocast("cuda", dtype=self.torch.bfloat16)
        return self.torch.autocast("cpu", enabled=False)

    def detect(self, image_bgr: np.ndarray, prompts: str, box_threshold: float, text_threshold: float) -> list[dict[str, Any]]:
        from PIL import Image

        torch = self.torch
        pil = Image.fromarray(image_bgr[:, :, ::-1])
        text = prompts.lower().strip()
        inputs = self.processor(images=pil, text=text, return_tensors="pt").to(self.device)
        with torch.inference_mode():
            outputs = self.gdino(**inputs)
        # The keyword for the box threshold was renamed between transformers releases.
        try:
            res = self.processor.post_process_grounded_object_detection(
                outputs, inputs.input_ids, threshold=box_threshold, text_threshold=text_threshold, target_sizes=[pil.size[::-1]])[0]
        except TypeError:
            res = self.processor.post_process_grounded_object_detection(
                outputs, inputs.input_ids, box_threshold=box_threshold, text_threshold=text_threshold, target_sizes=[pil.size[::-1]])[0]
        labels = res.get("text_labels", res.get("labels"))
        return [{"xyxy": tuple(float(v) for v in b), "label": str(lbl), "score": float(s)}
                for b, lbl, s in zip(res["boxes"].cpu().numpy(), labels, res["scores"].cpu().numpy())]

    def segment(self, image_bgr: np.ndarray, boxes_xyxy: list[tuple[float, float, float, float]]) -> list[np.ndarray]:
        torch = self.torch
        out = []
        with torch.inference_mode(), self._autocast():
            self.image_predictor.set_image(np.ascontiguousarray(image_bgr[:, :, ::-1]))
            for b in boxes_xyxy:
                masks, _scores, _ = self.image_predictor.predict(box=np.array(b, dtype=np.float32), multimask_output=False)
                out.append(np.asarray(masks).reshape(-1, *np.asarray(masks).shape[-2:])[0] > 0)
        return out

    def propagate(self, frames_bgr: list[np.ndarray], init_masks: dict[int, np.ndarray]) -> Iterator[tuple[int, dict[int, np.ndarray]]]:
        import cv2

        torch = self.torch
        tmp = Path(tempfile.mkdtemp(prefix="gsam2_"))
        try:
            # SAM 2 reads a folder of numbered JPEG files, so the chunk is written out first.
            for i, f in enumerate(frames_bgr):
                cv2.imwrite(str(tmp / f"{i:05d}.jpg"), f, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
            with torch.inference_mode(), self._autocast():
                state = self.video_predictor.init_state(video_path=str(tmp))
                for oid, m in init_masks.items():
                    self.video_predictor.add_new_mask(state, frame_idx=0, obj_id=int(oid), mask=m)
                for idx, obj_ids, logits in self.video_predictor.propagate_in_video(state):
                    yield int(idx), {int(o): (logits[k] > 0).squeeze().cpu().numpy() for k, o in enumerate(obj_ids)}
                self.video_predictor.reset_state(state)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
