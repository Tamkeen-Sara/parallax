"""Losses for Re-ID training. Needs torch."""

from __future__ import annotations

import torch
from torch import nn


class BatchHardTripletLoss(nn.Module):
    """Batch-hard triplet loss (Hermans et al., 2017).

    For every anchor in a P x K batch it takes the farthest image of the same identity and the
    closest image of a different identity, and asks the second to be at least ``margin``
    farther than the first in Euclidean distance. Mining inside the batch is why the sampler
    must guarantee K images per identity.
    """

    def __init__(self, margin: float = 0.3):
        super().__init__()
        self.margin = margin

    def forward(self, feats: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        feats = feats.float()
        dist = torch.cdist(feats, feats, p=2).clamp_min(1e-12)
        same = labels.unsqueeze(0) == labels.unsqueeze(1)
        hardest_pos = (dist * same.float()).max(dim=1).values
        hardest_neg = dist.masked_fill(same, float("inf")).min(dim=1).values
        return torch.relu(hardest_pos - hardest_neg + self.margin).mean()


def id_loss(label_smoothing: float) -> nn.Module:
    return nn.CrossEntropyLoss(label_smoothing=label_smoothing)
