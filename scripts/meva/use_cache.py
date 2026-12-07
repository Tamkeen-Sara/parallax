"""Make site A replay from a downloaded perception cache and its display proxies.

    python scripts/meva/use_cache.py --run runs/kaggle/perception-cache-meva-a

Moves the cache and the proxies of a finished D2 run (``parallax kaggle run`` output) into
``data/meva_a/cache`` and ``data/meva_a/proxy``, sets ``frame_size`` on every recording of
``configs/sites/meva_a.yaml`` from the cache, and reports any recording whose proxy is missing.
Public data only (MEVA, CC BY 4.0).
"""

from __future__ import annotations

import argparse
import pickle
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from parallax.pipelines.data.meva import apply_proxies  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--run", type=Path, required=True, help="folder of the Kaggle run, holding output/")
    ap.add_argument("--data", type=Path, default=ROOT / "data/meva_a")
    ap.add_argument("--site-file", type=Path, default=ROOT / "configs/sites/meva_a.yaml")
    a = ap.parse_args(argv)
    out = a.run / "output"
    caches = sorted(out.rglob("*_cache.pkl"))
    if not caches:
        raise SystemExit(f"no *_cache.pkl under {out}")
    (a.data / "cache").mkdir(parents=True, exist_ok=True)
    (a.data / "proxy").mkdir(parents=True, exist_ok=True)
    cache = a.data / "cache" / caches[0].name
    shutil.move(str(caches[0]), cache)
    moved = 0
    for p in out.rglob("*.mp4"):
        shutil.move(str(p), a.data / "proxy" / p.name)
        moved += 1
    with open(cache, "rb") as fh:
        meta = pickle.load(fh)["meta"]
    text, missing = apply_proxies(a.site_file.read_text(encoding="utf-8"), meta.get("proxies", {}))
    a.site_file.write_text(text, encoding="utf-8")
    absent = [n for n, info in meta.get("proxies", {}).items() if not (a.data / "proxy" / info["file"]).exists()]
    print(f"cache {cache} ({cache.stat().st_size / 1e6:.0f} MB, {meta['frames']} frames, channels {sorted(meta.get('channels', {}))});"
          f" {moved} proxies moved; {len(missing)} recordings without a proxy in the cache; {len(absent)} proxy files absent")
    return 1 if (missing or absent) else 0


if __name__ == "__main__":
    sys.exit(main())
