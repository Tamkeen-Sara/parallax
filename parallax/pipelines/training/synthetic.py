"""A tiny synthetic person re-identification dataset in Market-1501 format.

Each identity is a stick figure made of coloured blocks: a head, an upper body and a lower
body, with an optional stripe pattern on the upper body. Cameras change the background, apply
a colour cast and a brightness shift, and every image gets a random shift, scale and pixel
noise. That is enough for a small network to learn something real in a few CPU seconds, and
hard enough that evaluation numbers are not trivially perfect, which makes the smoke test a
meaningful check of the whole pipeline rather than of file handling only.

Only NumPy and OpenCV are used, so the generator works without torch.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

_PALETTE = np.array(
    [
        [220, 40, 40], [40, 160, 60], [40, 70, 200], [230, 210, 40], [240, 240, 240],
        [30, 30, 30], [150, 60, 170], [250, 140, 30], [110, 70, 40], [60, 200, 210],
        [200, 120, 160], [128, 128, 128],
    ],
    dtype=np.float32,
)


def _identity_traits(rng: np.random.Generator, n_ids: int) -> list[dict]:
    traits = []
    seen = set()
    while len(traits) < n_ids:
        upper, lower = int(rng.integers(len(_PALETTE))), int(rng.integers(len(_PALETTE)))
        stripes = int(rng.integers(3))
        key = (upper, lower, stripes)
        # Allow repeats only once the space of distinct combinations is used up.
        if key in seen and len(seen) < len(_PALETTE) ** 2 * 3:
            continue
        seen.add(key)
        traits.append(
            {
                "upper": _PALETTE[upper],
                "lower": _PALETTE[lower],
                "stripes": stripes,
                "head": _PALETTE[int(rng.integers(len(_PALETTE)))] * 0.4 + np.array([150, 110, 90], np.float32) * 0.6,
                "width": float(rng.uniform(0.38, 0.55)),
            }
        )
    return traits


def _camera_style(rng: np.random.Generator, n_cams: int) -> list[dict]:
    return [
        {
            "background": rng.uniform(40, 200, size=3).astype(np.float32),
            "cast": rng.uniform(0.85, 1.15, size=3).astype(np.float32),
            "brightness": float(rng.uniform(-25, 25)),
        }
        for _ in range(n_cams)
    ]


def render_person(trait: dict, cam: dict, rng: np.random.Generator, size: tuple[int, int] = (128, 64), noise: float = 12.0) -> np.ndarray:
    """Render one RGB crop of shape (H, W, 3), dtype uint8."""
    h, w = size
    img = np.empty((h, w, 3), np.float32)
    img[:] = cam["background"] + rng.normal(0, 8, size=3)
    scale = rng.uniform(0.85, 1.0)
    cx = w / 2 + rng.uniform(-0.08, 0.08) * w
    top = rng.uniform(0.02, 0.08) * h
    body_h = (h - top) * scale
    half_w = trait["width"] * w * scale / 2

    def block(y0: float, y1: float, x0: float, x1: float, colour: np.ndarray) -> None:
        r0, r1 = int(max(0, y0)), int(min(h, y1))
        c0, c1 = int(max(0, x0)), int(min(w, x1))
        if r1 > r0 and c1 > c0:
            img[r0:r1, c0:c1] = colour

    head_h = body_h * 0.16
    block(top, top + head_h, cx - half_w * 0.45, cx + half_w * 0.45, trait["head"])
    up0, up1 = top + head_h, top + body_h * 0.55
    block(up0, up1, cx - half_w, cx + half_w, trait["upper"])
    if trait["stripes"]:
        n = 3 if trait["stripes"] == 1 else 5
        band = (up1 - up0) / (2 * n)
        for i in range(n):
            y = up0 + (2 * i + 1) * band
            block(y, y + band, cx - half_w, cx + half_w, trait["upper"] * 0.45)
    block(up1, top + body_h, cx - half_w * 0.85, cx + half_w * 0.85, trait["lower"])
    # A gap between the legs makes the lower block look like legs and adds a shape cue.
    block(up1 + (body_h * 0.45) * 0.3, top + body_h, cx - half_w * 0.08, cx + half_w * 0.08, cam["background"])

    img = img * cam["cast"] + cam["brightness"]
    img += rng.normal(0, noise, size=img.shape)
    return np.clip(img, 0, 255).astype(np.uint8)


def make_synthetic_market(
    root: str | Path,
    n_train_ids: int = 16,
    n_test_ids: int = 8,
    n_cams: int = 3,
    images_per_cam: int = 4,
    size: tuple[int, int] = (128, 64),
    seed: int = 0,
    junk_images: int = 2,
    overwrite: bool = False,
) -> Path:
    """Write a Market-1501-format dataset and return its root.

    Training identities and test identities are disjoint, as in the real benchmark. The query
    split holds one image per test identity per camera; the gallery holds the rest plus a few
    junk images (person id -1) that the reader must ignore.
    """
    import cv2

    root = Path(root)
    marker = root / "bounding_box_train"
    if marker.is_dir() and not overwrite and any(marker.iterdir()):
        return root
    for sub in ("bounding_box_train", "query", "bounding_box_test"):
        (root / sub).mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    traits = _identity_traits(rng, n_train_ids + n_test_ids)
    cams = _camera_style(rng, n_cams)

    def save(sub: str, pid: int, cam_idx: int, frame: int, n: int, img: np.ndarray) -> None:
        pid_txt = f"{pid:04d}" if pid >= 0 else "-1"
        name = f"{pid_txt}_c{cam_idx + 1}s1_{frame:06d}_{n:02d}.jpg"
        cv2.imwrite(str(root / sub / name), cv2.cvtColor(img, cv2.COLOR_RGB2BGR), [int(cv2.IMWRITE_JPEG_QUALITY), 95])

    frame = 0
    for i in range(n_train_ids):
        pid = i + 1
        for c in range(n_cams):
            for n in range(images_per_cam):
                frame += 25
                save("bounding_box_train", pid, c, frame, n, render_person(traits[i], cams[c], rng, size))
    for i in range(n_test_ids):
        pid = n_train_ids + i + 1
        trait = traits[n_train_ids + i]
        for c in range(n_cams):
            for n in range(images_per_cam):
                frame += 25
                sub = "query" if n == 0 else "bounding_box_test"
                save(sub, pid, c, frame, n, render_person(trait, cams[c], rng, size))
    for j in range(junk_images):
        frame += 25
        junk = (rng.uniform(0, 255, size=(size[0], size[1], 3))).astype(np.uint8)
        save("bounding_box_test", -1, j % n_cams, frame, 0, junk)
    return root


def make_synthetic_folder(root: str | Path, n_ids: int = 6, images_per_id: int = 6, n_cams: int = 2, seed: int = 0) -> Path:
    """Write a folder-per-identity dataset (``root/<identity>/<image>.jpg``) for format tests."""
    import cv2

    root = Path(root)
    rng = np.random.default_rng(seed)
    traits = _identity_traits(rng, n_ids)
    cams = _camera_style(rng, n_cams)
    for i in range(n_ids):
        d = root / f"person_{i:03d}"
        d.mkdir(parents=True, exist_ok=True)
        for n in range(images_per_id):
            c = n % n_cams
            img = render_person(traits[i], cams[c], rng)
            cv2.imwrite(str(d / f"img_c{c + 1}_{n:03d}.jpg"), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
    return root
