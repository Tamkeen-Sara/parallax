"""Re-ID network: a backbone, a projection to the embedding size, and a BNNeck head.

This module needs torch. It is only imported from inside training functions, so importing
``parallax.pipelines.training`` itself does not require torch.

The design follows CLIP-ReID's stage two network. Its stage one (learned text prompts, see
``prompt.py``) is optional through ``prompt_stage`` in the training config; when it runs, the text
tower comes from the same CLIP model as the image tower, which ``load_clip`` loads once:

* ``features = proj(backbone(x))`` is the embedding trained by the triplet loss.
* ``bn = BatchNorm1d(features)`` with a frozen bias is the BNNeck. The identity classifier
  (no bias) reads the BN output and is trained with label-smoothed cross entropy. Putting
  the two losses on either side of the BN layer stops them from pulling the same feature
  space in conflicting directions.
* At inference the model returns the BN output. In evaluation mode BN is a fixed affine map,
  so it exports to ONNX as a plain scale and shift.
"""

from __future__ import annotations

import math
from typing import Optional

import torch
from torch import nn
from torch.nn import functional as F

CLIP_MEAN = [0.48145466, 0.4578275, 0.40821073]
CLIP_STD = [0.26862954, 0.26130258, 0.27577711]


class TinyBackbone(nn.Module):
    """A small randomly initialised CNN for tests. No downloads, a few hundred thousand parameters."""

    def __init__(self, width: int = 32):
        super().__init__()

        def block(cin: int, cout: int) -> nn.Sequential:
            return nn.Sequential(nn.Conv2d(cin, cout, 3, stride=2, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True))

        self.body = nn.Sequential(block(3, width), block(width, width * 2), block(width * 2, width * 4))
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.out_dim = width * 4

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.flatten(self.pool(self.body(x)), 1)


def _resize_clip_positional_embedding(visual: nn.Module, input_size: list[int]) -> None:
    """Interpolate CLIP's 14x14 patch position grid to the Re-ID input grid (16x8 for 256x128).

    CLIP ViT-B/16 was trained on 224x224 squares. Person crops are tall, so the learned grid of
    position embeddings is resized bicubically to the new number of patch rows and columns,
    which is what CLIP-ReID does as well.
    """
    patch = visual.conv1.kernel_size[0]
    h, w = input_size
    if h % patch or w % patch:
        raise ValueError(f"input_size {input_size} must be divisible by the patch size {patch}")
    pe = visual.positional_embedding.data
    cls_tok, grid = pe[:1], pe[1:]
    old = int(math.sqrt(grid.shape[0]))
    gh, gw = h // patch, w // patch
    if (gh, gw) == (old, old):
        return
    grid = grid.reshape(1, old, old, -1).permute(0, 3, 1, 2)
    grid = F.interpolate(grid.float(), size=(gh, gw), mode="bicubic", align_corners=False)
    grid = grid.permute(0, 2, 3, 1).reshape(gh * gw, -1).to(pe.dtype)
    visual.positional_embedding = nn.Parameter(torch.cat([cls_tok, grid], dim=0))
    if hasattr(visual, "grid_size"):
        visual.grid_size = (gh, gw)
    if hasattr(visual, "image_size"):
        visual.image_size = (h, w)


def load_clip(backbone: str, weights: Optional[str] = None) -> nn.Module:
    """A whole open_clip CLIP model: OpenAI ViT-B/16, or a tiny random one for CPU tests without downloads."""
    try:
        import open_clip
    except ImportError as e:
        raise ImportError(
            f"backbone '{backbone}' needs open_clip. Install it with: pip install open_clip_torch. "
            "For CPU tests without downloads use backbone: tiny-test."
        ) from e
    if backbone == "tiny-clip-test":
        return open_clip.CLIP(
            embed_dim=32,
            vision_cfg=dict(layers=1, width=32, head_width=16, patch_size=16, image_size=32),
            text_cfg=dict(context_length=77, vocab_size=49408, width=32, heads=2, layers=1),
        )
    try:
        return open_clip.create_model("ViT-B-16", pretrained=weights or "openai")
    except Exception as e:
        raise RuntimeError(
            "could not load CLIP ViT-B/16 weights. On Kaggle, turn on Internet in the notebook settings, "
            "or attach a dataset with the checkpoint and set backbone_weights to its path. "
            f"Original error: {e}"
        ) from e


class ClipVisualBackbone(nn.Module):
    """The image tower of a CLIP model through open_clip, including CLIP's own projection (768 to 512 for ViT-B/16)."""

    def __init__(self, input_size: list[int], clip_model: nn.Module):
        super().__init__()
        self.visual = clip_model.visual
        _resize_clip_positional_embedding(self.visual, input_size)
        self.out_dim = int(getattr(self.visual, "output_dim", 512))
        with torch.no_grad():
            probe = self.visual(torch.zeros(1, 3, *input_size))
        if probe.shape[-1] != self.out_dim:
            raise RuntimeError(f"CLIP visual tower returned {tuple(probe.shape)}, expected last dimension {self.out_dim}")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.visual(x)


class ReidNet(nn.Module):
    def __init__(self, backbone: nn.Module, feat_dim: int, embedding_dim: int, num_classes: int):
        super().__init__()
        self.backbone = backbone
        self.proj = nn.Identity() if feat_dim == embedding_dim else nn.Linear(feat_dim, embedding_dim)
        self.bnneck = nn.BatchNorm1d(embedding_dim)
        self.bnneck.bias.requires_grad_(False)
        self.classifier = nn.Linear(embedding_dim, num_classes, bias=False)
        nn.init.normal_(self.classifier.weight, std=0.001)

    def head_parameters(self) -> list[nn.Parameter]:
        return [p for m in (self.proj, self.bnneck, self.classifier) for p in m.parameters() if p.requires_grad]

    def forward(self, x: torch.Tensor):
        feat = self.proj(self.backbone(x))
        bn = self.bnneck(feat)
        if self.training:
            return feat, self.classifier(bn)
        return bn


def build_model(
    backbone: str, input_size: list[int], embedding_dim: int, num_classes: int, weights: Optional[str] = None, clip_model: Optional[nn.Module] = None
) -> ReidNet:
    """The Re-ID network. Pass ``clip_model`` (from ``load_clip``) to share it with the text tower of stage one."""
    if backbone == "tiny-test":
        bb: nn.Module = TinyBackbone()
    elif backbone in ("clip-vit-b16", "tiny-clip-test"):
        bb = ClipVisualBackbone(input_size, clip_model if clip_model is not None else load_clip(backbone, weights))
    else:
        raise ValueError(f"unknown backbone '{backbone}', expected clip-vit-b16, tiny-clip-test or tiny-test")
    return ReidNet(bb, bb.out_dim, embedding_dim, num_classes)


def preprocess_stats(backbone: str) -> tuple[list[float], list[float]]:
    """Normalisation constants. The tiny test backbone uses CLIP's too, so bundles look the same."""
    return CLIP_MEAN, CLIP_STD
