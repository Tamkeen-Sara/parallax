"""Dataset readers for person re-identification.

Every reader returns plain lists of ``Sample(path, pid, camid)`` and does not import torch, so
the evaluation pipeline can reuse them. Three on-disk formats are supported:

* Market-1501: ``bounding_box_train``, ``query``, ``bounding_box_test``. File names start with
  ``<pid>_c<cam>``. Person id ``-1`` marks junk detections and is dropped everywhere; person
  id ``0`` marks distractors, which are dropped from training but kept in the gallery, as in
  the standard protocol.
* Celeb-reID: ``train``, ``query``, ``gallery`` with names that start ``<pid>_<n>``. The data
  set has no camera ids, so the second field acts as a pseudo camera. This matches the common
  practice of treating each image as its own view, which makes same-camera exclusion remove
  only the image itself.
* Folder per identity: ``root/<identity>/<image>``, optionally under ``train``, ``query`` and
  ``gallery`` split folders. Camera ids come from a ``c<digits>`` or ``cam<digits>`` token in
  the file name when present; otherwise each image gets a unique pseudo camera.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Optional

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

_MARKET_RE = re.compile(r"^(-?\d+)_c(\d+)")
_CELEB_RE = re.compile(r"^(-?\d+)_c?(\d+)")
_CAM_TOKEN_RE = re.compile(r"(?:^|[_\-.])c(?:am)?(\d+)", re.IGNORECASE)


@dataclass(frozen=True)
class Sample:
    path: str
    pid: int
    camid: int


@dataclass
class ReidSplits:
    """Train, query and gallery samples of one dataset. ``train`` pids are not yet relabelled."""

    name: str
    train: list[Sample]
    query: list[Sample]
    gallery: list[Sample]
    root: str

    def summary(self) -> dict:
        return {
            "name": self.name,
            "train_images": len(self.train),
            "train_ids": len({s.pid for s in self.train}),
            "query_images": len(self.query),
            "gallery_images": len(self.gallery),
        }


def _images(d: Path) -> list[Path]:
    if not d.is_dir():
        return []
    return sorted(p for p in d.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS)


def _parse_dir(d: Path, pattern: re.Pattern, keep_distractors: bool) -> list[Sample]:
    out = []
    for p in _images(d):
        m = pattern.match(p.name)
        if not m:
            continue
        pid, cam = int(m.group(1)), int(m.group(2))
        if pid == -1:
            continue
        if pid == 0 and not keep_distractors:
            continue
        out.append(Sample(str(p), pid, cam))
    return out


def read_market1501(root: str | Path, name: str = "market1501") -> ReidSplits:
    root = Path(root)
    tr, q, g = root / "bounding_box_train", root / "query", root / "bounding_box_test"
    if not tr.is_dir() and not q.is_dir():
        raise FileNotFoundError(f"{root} does not look like Market-1501: expected bounding_box_train, query, bounding_box_test")
    return ReidSplits(
        name=name,
        train=_parse_dir(tr, _MARKET_RE, keep_distractors=False),
        query=_parse_dir(q, _MARKET_RE, keep_distractors=False),
        gallery=_parse_dir(g, _MARKET_RE, keep_distractors=True),
        root=str(root),
    )


def read_celebreid(root: str | Path, name: str = "celebreid") -> ReidSplits:
    root = Path(root)
    if not (root / "train").is_dir() and not (root / "query").is_dir():
        raise FileNotFoundError(f"{root} does not look like Celeb-reID: expected train, query, gallery")
    return ReidSplits(
        name=name,
        train=_parse_dir(root / "train", _CELEB_RE, keep_distractors=False),
        query=_parse_dir(root / "query", _CELEB_RE, keep_distractors=False),
        gallery=_parse_dir(root / "gallery", _CELEB_RE, keep_distractors=True),
        root=str(root),
    )


def _folder_samples(d: Path, pid_map: dict[str, int], cam_counter: list[int]) -> list[Sample]:
    out = []
    for ident in sorted(p for p in d.iterdir() if p.is_dir()):
        pid = pid_map.setdefault(ident.name, len(pid_map) + 1)
        for img in _images(ident):
            m = _CAM_TOKEN_RE.search(img.stem)
            if m:
                cam = int(m.group(1))
            else:
                # A unique pseudo camera per image: same-camera exclusion then removes only the image itself.
                cam_counter[0] += 1
                cam = 100_000 + cam_counter[0]
            out.append(Sample(str(img), pid, cam))
    return out


def read_folder(root: str | Path, name: str = "folder", query_per_id: int = 1, train_fraction: float = 1.0) -> ReidSplits:
    """Read a folder-per-identity dataset.

    With ``train``/``query``/``gallery`` sub-folders the split is taken as given. Without them,
    identities are split by ``train_fraction`` (sorted order, so the split is deterministic) and
    each held-out identity gives its first ``query_per_id`` images to the query set.
    """
    root = Path(root)
    if not root.is_dir():
        raise FileNotFoundError(f"folder dataset root does not exist: {root}")
    pid_map: dict[str, int] = {}
    counter = [0]
    if (root / "train").is_dir() or (root / "query").is_dir():
        train = _folder_samples(root / "train", pid_map, counter) if (root / "train").is_dir() else []
        query = _folder_samples(root / "query", pid_map, counter) if (root / "query").is_dir() else []
        gallery = _folder_samples(root / "gallery", pid_map, counter) if (root / "gallery").is_dir() else []
        return ReidSplits(name, train, query, gallery, str(root))
    samples = _folder_samples(root, pid_map, counter)
    pids = sorted({s.pid for s in samples})
    n_train = int(round(len(pids) * train_fraction))
    train_ids = set(pids[:n_train])
    train = [s for s in samples if s.pid in train_ids]
    query, gallery = [], []
    seen: dict[int, int] = {}
    for s in samples:
        if s.pid in train_ids:
            continue
        if seen.get(s.pid, 0) < query_per_id:
            query.append(s)
            seen[s.pid] = seen.get(s.pid, 0) + 1
        else:
            gallery.append(s)
    return ReidSplits(name, train, query, gallery, str(root))


def read_dataset(fmt: str, root: str | Path, name: str, **kwargs) -> ReidSplits:
    if fmt in ("market1501", "synthetic"):
        return read_market1501(root, name)
    if fmt == "celebreid":
        return read_celebreid(root, name)
    if fmt == "folder":
        return read_folder(root, name, **kwargs)
    raise ValueError(f"unknown dataset format '{fmt}', expected market1501, celebreid, folder or synthetic")


_MARKERS = {
    "market1501": ("bounding_box_train",),
    "synthetic": ("bounding_box_train",),
    "celebreid": ("train", "query", "gallery"),
}


def discover_root(fmt: str, root: str, name: str, search_dirs: Optional[Iterable[str | Path]] = None, max_depth: int = 5) -> Optional[Path]:
    """Find a dataset folder when the configured root does not exist.

    Kaggle mounts an attached dataset under ``/kaggle/input/<slug>/...`` and the inner folder
    name varies between mirrors (for example ``Market-1501-v15.09.15``). This walks the search
    directories breadth first, looks for a folder that has the format's marker sub-folders, and
    prefers one whose path mentions the dataset name.
    """
    if root and Path(root).is_dir():
        return Path(root)
    markers = _MARKERS.get(fmt)
    if not markers:
        return None
    dirs = [Path(d) for d in (search_dirs if search_dirs is not None else ["/kaggle/input", "data"])]
    hits: list[Path] = []
    frontier = [(d, 0) for d in dirs if d.is_dir()]
    while frontier:
        d, depth = frontier.pop(0)
        if all((d / m).is_dir() for m in markers):
            hits.append(d)
            continue
        if depth >= max_depth:
            continue
        try:
            children = sorted(c for c in d.iterdir() if c.is_dir())
        except OSError:
            continue
        frontier.extend((c, depth + 1) for c in children)
    if not hits:
        return None
    key = re.sub(r"[^a-z0-9]", "", name.lower())
    hits.sort(key=lambda p: (key not in re.sub(r"[^a-z0-9]", "", str(p).lower()), len(str(p))))
    return hits[0]


def listing_fingerprint(samples: Iterable[Sample]) -> dict:
    """A cheap, stable fingerprint of a dataset: file count plus a hash of names and sizes.

    Hashing file contents of a 30k image dataset on every run is slow; names plus sizes detect
    the realistic failure modes (a different mirror, a partial copy, re-encoded images).
    """
    h = hashlib.sha256()
    n = 0
    for s in sorted(samples, key=lambda s: s.path):
        p = Path(s.path)
        try:
            size = p.stat().st_size
        except OSError:
            size = -1
        h.update(f"{p.parent.name}/{p.name}:{size};".encode())
        n += 1
    return {"files": n, "listing_sha256": h.hexdigest()[:16]}
