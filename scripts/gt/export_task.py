"""Export one finished ground truth task from CVAT in both formats, into the shared folder.

    python scripts/gt/export_task.py --task <task name or id> --out "G:/My Drive/parallax_gt/exports" --credentials my_cvat.txt --url http://<host>:8080

Two files are needed because of how CVAT works: "CVAT for video 1.1" holds the boxes and tracks, but it drops tags, so
the scene and notable labels would be lost without the "CVAT for images 1.1" export as well. Both are written as
<out>/<task name>/video.xml and images.xml. The credentials file holds CVAT_USERNAME and CVAT_PASSWORD.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from parallax.core.footage import FootageGuard, FootageWriteRefused  # noqa: E402
from parallax.pipelines.annotation.cvat import CvatClient, CvatError, xml_text_from_export  # noqa: E402

FORMATS = {"video.xml": "CVAT for video 1.1", "images.xml": "CVAT for images 1.1"}


def find_task(client: CvatClient, ref: str) -> tuple[int, str]:
    if ref.isdigit():
        return int(ref), client.task_status(int(ref))["name"]
    rows = client._send("GET", "/api/tasks", params={"search": ref, "page_size": 100}).json().get("results", [])
    matches = [r for r in rows if r["name"] == ref]
    if len(matches) != 1:
        raise CvatError(f"{len(matches)} tasks are named '{ref}'; pass the task id instead")
    return int(matches[0]["id"]), ref


def export_task(client: CvatClient, ref: str, out: Path) -> list[Path]:
    task_id, name = find_task(client, ref)
    folder = out / "".join(c if c.isalnum() or c in "-_." else "_" for c in name)
    folder.mkdir(parents=True, exist_ok=True)
    written = []
    for filename, fmt in FORMATS.items():
        path = folder / filename
        path.write_text(xml_text_from_export(client.export_annotations(task_id, fmt)), encoding="utf-8")
        written.append(path)
    return written


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--task", required=True)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--url", default="http://localhost:8080")
    ap.add_argument("--credentials", type=Path, default=Path("runs/cvat_credentials.txt"))
    ap.add_argument("--footage-root", type=Path, help="also taken from PARALLAX_FOOTAGE_ROOTS; the output may not be inside it")
    args = ap.parse_args()
    try:
        FootageGuard.for_roots([args.footage_root] if args.footage_root else []).check_output(args.out)
        creds = dict(line.strip().split("=", 1) for line in args.credentials.read_text(encoding="utf-8").splitlines() if "=" in line)
        client = CvatClient(args.url, creds["CVAT_USERNAME"], creds["CVAT_PASSWORD"])
        for p in export_task(client, args.task, args.out):
            print(f"wrote {p}")
    except (CvatError, FootageWriteRefused, OSError, KeyError) as e:
        print(f"Error: {e}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
