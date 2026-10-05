"""Torch datasets, transforms and the P x K identity sampler. Needs torch and torchvision."""

from __future__ import annotations

import random
from collections import defaultdict
from typing import Iterator, Sequence

import torch
from PIL import Image
from torch.utils.data import Dataset, Sampler

from parallax.pipelines.training.reid.datasets import Sample


class ImageDataset(Dataset):
    def __init__(self, samples: Sequence[Sample], labels: Sequence[int], transform):
        assert len(samples) == len(labels)
        self.samples = list(samples)
        self.labels = list(labels)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, i: int):
        s = self.samples[i]
        img = Image.open(s.path).convert("RGB")
        return self.transform(img), self.labels[i], s.camid


def build_transforms(input_size: Sequence[int], mean: Sequence[float], std: Sequence[float], train: bool):
    from torchvision import transforms as T

    size = (int(input_size[0]), int(input_size[1]))
    # Bilinear resizing matches the platform's runtime adapter (cv2 INTER_LINEAR), so the model
    # sees the same pixels in training, in the bundle's evaluation and in deployment.
    resize = T.Resize(size, interpolation=T.InterpolationMode.BILINEAR)
    if not train:
        return T.Compose([resize, T.ToTensor(), T.Normalize(mean, std)])
    pad = max(2, size[1] // 12)
    return T.Compose(
        [
            resize,
            T.RandomHorizontalFlip(p=0.5),
            T.Pad(pad),
            T.RandomCrop(size),
            T.ToTensor(),
            T.Normalize(mean, std),
            T.RandomErasing(p=0.5, value=0),
        ]
    )


class PKBatchSampler(Sampler[list[int]]):
    """Yields batches of P identities with K images each.

    Each epoch, every identity's images are shuffled and cut into chunks of K (identities with
    fewer than K images are resampled with replacement). Batches are then formed by drawing P
    identities that still have chunks left, so an epoch covers roughly every training image
    once, which is how the torchreid and CLIP-ReID samplers behave.
    """

    def __init__(self, labels: Sequence[int], P: int, K: int, seed: int = 0, max_batches: int | None = None):
        self.P, self.K = P, K
        self.index_by_label: dict[int, list[int]] = defaultdict(list)
        for i, lab in enumerate(labels):
            self.index_by_label[int(lab)].append(i)
        if len(self.index_by_label) < P:
            raise ValueError(f"the training set has {len(self.index_by_label)} identities, fewer than P={P}; lower P")
        self.seed = seed
        self.epoch = 0
        self.max_batches = max_batches
        chunks = sum(max(1, len(v) // K) for v in self.index_by_label.values())
        self._len = max(1, chunks // P)
        if max_batches:
            self._len = min(self._len, max_batches)

    def limit(self, max_batches: int) -> None:
        """Cap the number of batches per epoch (smoke runs and max_steps_per_epoch)."""
        self.max_batches = max_batches
        self._len = max(1, min(self._len, max_batches))

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __len__(self) -> int:
        return self._len

    def __iter__(self) -> Iterator[list[int]]:
        rng = random.Random(self.seed * 10_007 + self.epoch)
        pools: dict[int, list[list[int]]] = {}
        for lab, idxs in self.index_by_label.items():
            idxs = list(idxs)
            if len(idxs) < self.K:
                idxs = idxs + [rng.choice(idxs) for _ in range(self.K - len(idxs))]
            rng.shuffle(idxs)
            pools[lab] = [idxs[i : i + self.K] for i in range(0, len(idxs) - self.K + 1, self.K)]
        available = [lab for lab, ch in pools.items() if ch]
        produced = 0
        while len(available) >= self.P and produced < self._len:
            chosen = rng.sample(available, self.P)
            batch: list[int] = []
            for lab in chosen:
                batch.extend(pools[lab].pop())
                if not pools[lab]:
                    available.remove(lab)
            produced += 1
            yield batch


@torch.no_grad()
def extract_features(model: torch.nn.Module, samples: Sequence[Sample], transform, device: torch.device, batch_size: int = 128, num_workers: int = 0, amp: bool = False):
    """Run the model in evaluation mode over samples. Returns a float32 NumPy array [N, D]."""
    from torch.utils.data import DataLoader

    model.eval()
    ds = ImageDataset(samples, [0] * len(samples), transform)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=device.type == "cuda")
    out = []
    for x, _, _ in loader:
        x = x.to(device, non_blocking=True)
        if amp and device.type == "cuda":
            with torch.autocast("cuda", dtype=torch.float16):
                f = model(x)
        else:
            f = model(x)
        out.append(f.float().cpu())
    return torch.cat(out).numpy() if out else torch.zeros(0, 1).numpy()
