"""CLIP-ReID stage one: a learned text description for every training identity.

CLIP-ReID (Li, Sun and Li, AAAI 2023) trains in two stages. In stage one both CLIP towers are frozen
and only a few word vectors per identity are learned, in the sentence "A photo of a X X X X person.",
where the four X positions are those vectors. The loss pulls each image towards the sentence of its
own identity and away from the others, in both directions (image to text and text to image), so each
identity ends up with a text feature that summarises how CLIP sees that person. In stage two the image
tower is fine-tuned with the usual identity and triplet losses plus an image to text cross entropy
against those fixed text features, which is what lifts it above the plain fine-tuning baseline.

This module needs torch and open_clip; it is imported only from inside training functions.
"""

from __future__ import annotations

import torch
from torch import nn


def _tokenize(texts: list[str]) -> torch.Tensor:
    import open_clip

    return open_clip.tokenize(texts)


class TextTower(nn.Module):
    """The text half of a CLIP model, fed word vectors instead of token ids. Its weights stay frozen."""

    def __init__(self, clip_model: nn.Module):
        super().__init__()
        self.positional_embedding = clip_model.positional_embedding
        self.transformer = clip_model.transformer
        self.ln_final = clip_model.ln_final
        self.text_projection = clip_model.text_projection
        self.register_buffer("attn_mask", clip_model.attn_mask, persistent=False)
        for p in self.parameters():
            p.requires_grad_(False)

    def forward(self, prompts: torch.Tensor, tokens: torch.Tensor) -> torch.Tensor:
        x = prompts + self.positional_embedding.to(prompts.dtype)
        batch_first = getattr(self.transformer, "batch_first", True)
        if not batch_first:
            x = x.permute(1, 0, 2)
        x = self.transformer(x, attn_mask=self.attn_mask)
        if not batch_first:
            x = x.permute(1, 0, 2)
        x = self.ln_final(x)
        # The sentence's feature is read at its end token, which has the largest token id.
        x = x[torch.arange(x.shape[0], device=x.device), tokens.argmax(dim=-1)]
        if isinstance(self.text_projection, nn.Linear):
            return self.text_projection(x)
        return x @ self.text_projection


class PromptLearner(nn.Module):
    """``n_ctx`` learned word vectors per identity, placed inside a fixed sentence."""

    def __init__(self, clip_model: nn.Module, num_classes: int, n_ctx: int = 4):
        super().__init__()
        lead = "A photo of a"
        template = f"{lead} {' '.join(['X'] * n_ctx)} person."
        tokens = _tokenize([template])
        n_lead = len(_tokenize([lead])[0].nonzero()) - 1  # start token plus the lead words, without the end token
        with torch.no_grad():
            emb = clip_model.token_embedding(tokens).float()
        self.register_buffer("tokens", tokens, persistent=False)
        self.register_buffer("prefix", emb[:, :n_lead], persistent=False)
        self.register_buffer("suffix", emb[:, n_lead + n_ctx :], persistent=False)
        self.ctx = nn.Parameter(torch.randn(num_classes, n_ctx, emb.shape[-1]) * 0.02)
        self.n_ctx = n_ctx

    def forward(self, labels: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        b = labels.shape[0]
        ctx = self.ctx[labels]
        prompts = torch.cat([self.prefix.expand(b, -1, -1), ctx, self.suffix.expand(b, -1, -1)], dim=1)
        return prompts, self.tokens.expand(b, -1)


def supcon(anchor: torch.Tensor, contrast: torch.Tensor, a_labels: torch.Tensor, c_labels: torch.Tensor) -> torch.Tensor:
    """Supervised contrastive loss as CLIP-ReID uses it: every contrast item of the same label is a positive."""
    logits = anchor.float() @ contrast.float().T
    logits = logits - logits.max(dim=1, keepdim=True).values.detach()
    log_prob = logits - torch.logsumexp(logits, dim=1, keepdim=True)
    mask = (a_labels[:, None] == c_labels[None, :]).float()
    return -((mask * log_prob).sum(1) / mask.sum(1).clamp_min(1.0)).mean()


@torch.no_grad()
def class_text_features(learner: PromptLearner, text: TextTower, num_classes: int, device, batch: int = 256) -> torch.Tensor:
    """The fixed text feature of every identity, for stage two's image to text loss."""
    out = []
    for i in range(0, num_classes, batch):
        labels = torch.arange(i, min(i + batch, num_classes), device=device)
        out.append(text(*learner(labels)).float())
    return torch.cat(out)
