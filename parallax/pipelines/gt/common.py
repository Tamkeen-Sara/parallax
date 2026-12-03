"""Shared pieces of the ground truth sprint scripts: the footage root, safe output paths, ranges and CSV files."""

from __future__ import annotations

import csv
import json
import os
from datetime import datetime, timezone, timedelta
from pathlib import Path
from typing import Iterable, Optional, Sequence

from parallax.core.footage import FootageGuard

ENV_FOOTAGE = "PARALLAX_FOOTAGE"
DEFAULT_SEED = 20261204
CAMPUS_TZ = timezone(timedelta(hours=5))
Range = tuple[float, float]


class GtError(RuntimeError):
    pass


def footage_root(arg: Optional[str | Path]) -> Path:
    """The footage folder from the command line or PARALLAX_FOOTAGE. It is never written to."""
    value = arg or os.environ.get(ENV_FOOTAGE)
    if not value:
        raise GtError(f"give the footage folder with --footage or set {ENV_FOOTAGE}")
    root = Path(value)
    if not root.is_dir():
        raise GtError(f"footage folder not found: {root}")
    return root.resolve()


def safe_output(out: str | Path, root: Optional[str | Path] = None) -> Path:
    """Resolve an output path and refuse it if it is inside the footage folder (hard rule 1)."""
    roots = [root] if root else []
    env = os.environ.get(ENV_FOOTAGE)
    if env:
        roots.append(env)
    return FootageGuard.for_roots(roots).check_output(out)


def merge_ranges(ranges: Iterable[Range]) -> list[Range]:
    out: list[list[float]] = []
    for a, b in sorted((float(a), float(b)) for a, b in ranges if b > a):
        if out and a <= out[-1][1]:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return [(a, b) for a, b in out]


def subtract_ranges(total: Range, bad: Iterable[Range]) -> list[Range]:
    """The parts of `total` not covered by any bad range."""
    a, end = total
    out: list[Range] = []
    for x, y in merge_ranges(bad):
        if y <= a or x >= end:
            continue
        if x > a:
            out.append((a, x))
        a = max(a, y)
    if a < end:
        out.append((a, end))
    return out


def intersect_ranges(left: Sequence[Range], right: Sequence[Range]) -> list[Range]:
    out = []
    for a, b in left:
        for c, d in right:
            lo, hi = max(a, c), min(b, d)
            if hi > lo:
                out.append((lo, hi))
    return merge_ranges(out)


def contains(ranges: Sequence[Range], a: float, b: float, slack: float = 0.01) -> bool:
    return any(x - slack <= a and b <= y + slack for x, y in ranges)


def read_csv(path: str | Path) -> list[dict[str, str]]:
    with open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path: str | Path, rows: Sequence[dict], columns: Sequence[str]) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(columns), extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    return p


def ranges_to_text(ranges: Sequence[Range]) -> str:
    return json.dumps([[round(a, 1), round(b, 1)] for a, b in ranges])


def ranges_from_text(text: str) -> list[Range]:
    return [(float(a), float(b)) for a, b in json.loads(text or "[]")]


def parse_when(text: str) -> datetime:
    t = datetime.fromisoformat(text)
    return t if t.tzinfo else t.replace(tzinfo=CAMPUS_TZ)
