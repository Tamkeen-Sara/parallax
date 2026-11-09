"""Protection for the campus footage folder.

The campus footage is the only copy and there is no backup, so every tool that reads it follows
three rules, and this module is where they live:

1. Nothing is ever written under a footage root. ``FootageGuard.check_output`` refuses any output
   path that is equal to, or inside, a footage root, and ``check_delete`` refuses any path a
   retention or cleanup job would remove there.
2. A run takes a snapshot of the tree (relative path, size and modification time) before and
   after, and reports any file added, removed or changed. The snapshot uses ``os.stat`` only and
   never opens a file.
3. Files are opened for reading only. Readers in the data pipeline use ffprobe or PyAV, which
   read container headers.

Footage roots come from the caller and from the ``PARALLAX_FOOTAGE_ROOTS`` environment variable
(paths separated by the system path separator), so a workstation can protect its footage folder
for every command at once.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Optional

ENV_ROOTS = "PARALLAX_FOOTAGE_ROOTS"


class FootageWriteRefused(RuntimeError):
    """Raised when a path that would be written or deleted lies inside a footage root."""


def _resolve(p: str | Path) -> Path:
    return Path(os.path.abspath(os.path.expanduser(str(p)))).resolve()


def env_roots() -> list[Path]:
    raw = os.environ.get(ENV_ROOTS, "")
    return [_resolve(p) for p in raw.split(os.pathsep) if p.strip()]


def is_inside(path: str | Path, root: str | Path) -> bool:
    """True when ``path`` is ``root`` itself or lies anywhere below it."""
    p, r = _resolve(path), _resolve(root)
    return p == r or r in p.parents


@dataclass
class FootageGuard:
    """The set of protected footage roots for one run."""

    roots: list[Path] = field(default_factory=list)

    @classmethod
    def for_roots(cls, roots: Iterable[str | Path] = ()) -> "FootageGuard":
        seen: list[Path] = []
        for r in [*(_resolve(x) for x in roots), *env_roots()]:
            if r not in seen:
                seen.append(r)
        return cls(seen)

    def root_containing(self, path: str | Path) -> Optional[Path]:
        return next((r for r in self.roots if is_inside(path, r)), None)

    def check_output(self, path: str | Path) -> Path:
        """Return the resolved path, or raise when it lies inside a footage root."""
        root = self.root_containing(path)
        if root is not None:
            raise FootageWriteRefused(
                f"refusing to write to {path}: it is inside the footage folder {root}, which is read only. "
                "Choose an output folder outside the footage folder."
            )
        return _resolve(path)

    def check_delete(self, path: str | Path) -> Path:
        """Return the resolved path, or raise when a cleanup job would delete inside a footage root."""
        root = self.root_containing(path)
        if root is not None:
            raise FootageWriteRefused(
                f"refusing to delete {path}: it is inside the footage folder {root}. Retention and cleanup "
                "jobs operate on the work area only."
            )
        return _resolve(path)


Snapshot = dict[str, tuple[int, int]]


def snapshot_tree(root: str | Path) -> Snapshot:
    """Relative path to (size in bytes, modification time in nanoseconds), without opening any file."""
    root = Path(root)
    state: Snapshot = {}
    for folder, _dirs, names in os.walk(root):
        for name in names:
            full = os.path.join(folder, name)
            try:
                info = os.stat(full)
            except OSError:
                continue
            state[Path(os.path.relpath(full, root)).as_posix()] = (info.st_size, info.st_mtime_ns)
    return state


@dataclass
class IntegrityReport:
    files_checked: int
    added: list[str]
    removed: list[str]
    changed: list[str]

    @property
    def unchanged(self) -> bool:
        return not (self.added or self.removed or self.changed)

    def to_dict(self) -> dict:
        return {"files_checked": self.files_checked, "added": self.added, "removed": self.removed,
                "changed": self.changed, "unchanged": self.unchanged}

    def lines(self) -> list[str]:
        out = [f"Integrity check of the footage folder: {self.files_checked} files, {len(self.added)} added, "
               f"{len(self.removed)} removed, {len(self.changed)} changed."]
        if self.unchanged:
            out.append("No file in the footage folder was added, removed or modified.")
        else:
            out.append("WARNING: the footage folder changed during this run. Stop and find out which program wrote there.")
            for label, items in (("added", self.added), ("removed", self.removed), ("changed", self.changed)):
                out += [f"  {label}: {p}" for p in items[:20]]
        return out


def compare_snapshots(before: Snapshot, after: Snapshot) -> IntegrityReport:
    return IntegrityReport(
        files_checked=len(before),
        added=sorted(set(after) - set(before)),
        removed=sorted(set(before) - set(after)),
        changed=sorted(p for p in set(before) & set(after) if before[p] != after[p]),
    )
