"""Write the small MEVA site A truth files into the repository, and fill the cameras of meva_a.yaml.

    python scripts/meva/convert.py                 # reads configs/meva/site_a_selection.json

The outputs and their formats are listed in ``configs/meva/site_a/README.md``. Only small files are
written; videos, per frame boxes and the site model stay in the Kaggle run output. Public data
(MEVA and MEVID, CC BY 4.0).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from parallax.pipelines.data.meva import convert  # noqa: E402

MARK = "cameras: []"


def site_cameras(selection: dict) -> list[dict]:
    """One site file camera per selected clip. The laptop plays the display proxy that D2 writes
    with the perception cache (data/meva_a/proxy); Kaggle maps the name back to the original video."""
    out = []
    for c in selection["clips"]:
        date, start = c["name"].split(".")[:2]
        out.append({"camera_id": c["camera"], "name": f"MEVA {c['camera']}", "location": f"MUTC {c['site']}", "site": "meva_a",
                    "source": f"data/meva_a/proxy/{c['name']}.r13.mp4",
                    "start_time": f"{date}T{start.replace('-', ':')}"})
    return out


def overlap_groups(selection: dict) -> list[list[str]]:
    sets: dict[str, set] = {}
    for c in selection["clips"]:
        if c["camera_set"]:
            sets.setdefault(c["camera_set"], set()).add(c["camera"])
    return [sorted(v) for _, v in sorted(sets.items()) if len(v) > 1]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--selection", type=Path, default=ROOT / "configs/meva/site_a_selection.json")
    ap.add_argument("--cache", type=Path, default=ROOT / "data/meva_a/raw")
    ap.add_argument("--out", type=Path, default=ROOT / "configs/meva/site_a")
    ap.add_argument("--site-file", type=Path, default=ROOT / "configs/sites/meva_a.yaml")
    a = ap.parse_args()
    sel = json.loads(a.selection.read_text())
    counts = convert(sel, a.cache, a.out)
    print(json.dumps(counts, indent=1))
    text = a.site_file.read_text(encoding="utf-8")
    cams = yaml.safe_dump(site_cameras(sel), sort_keys=False, width=200).rstrip("\n")
    groups = json.dumps(overlap_groups(sel))
    if MARK in text:
        text = text.replace(MARK, "cameras:\n" + cams, 1)
    text = text.replace("  overlap_groups: []", f"  overlap_groups: {groups}", 1)
    a.site_file.write_text(text, encoding="utf-8")
    print(f"{a.site_file}: {len(sel['clips'])} recordings, overlap groups {groups}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
