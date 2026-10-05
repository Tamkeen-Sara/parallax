"""Download a configurable subset of CHIRLA from Hugging Face.

CHIRLA (Bort et al., Scientific Data 2025, CC BY 4.0) is a long-term multi-camera Re-ID dataset:
22 identities filmed over seven real sessions across seven months, with clothing changes
between sessions. It is hosted as the gated dataset ``bdager/CHIRLA``. Before this script can
download anything you must:

1. log in to https://huggingface.co and open https://huggingface.co/datasets/bdager/CHIRLA,
2. accept the dataset's access conditions,
3. create a read token at https://huggingface.co/settings/tokens and export it as HF_TOKEN.

Files are listed with ``HfApi.list_repo_files`` and only the selected ones are downloaded, one
at a time. Nothing is bulk-copied. With ``--export-market`` the downloaded Re-ID crops are also
written as a Market-1501 style folder (``data/chirla/reid_market_format``) in which each
session acts as a camera, so the standard same-camera exclusion leaves only cross-session
matches, which is exactly the long-term protocol the ``reid-chirla-longterm`` suite measures.

Usage::

    HF_TOKEN=hf_xxx python scripts/fetch_chirla.py --max-identities 20 --max-images-per-session 3 --export-market

After a successful download, set ``agreement_on_file: true`` for chirla in configs/data/public.yaml.
"""

from __future__ import annotations

import argparse
import os
import re
import shutil
import sys
from collections import defaultdict
from pathlib import Path

REPO = "bdager/CHIRLA"
# Re-ID crops look like .../camera_<C>_<session timestamp>/<person id>/frame_<N>.<ext>
CROP_RE = re.compile(r"camera_(\d+)_([^/]+)/(\d+)/frame_(\d+)\.(png|jpg|jpeg)$", re.IGNORECASE)
GUIDANCE = (
    "CHIRLA is gated on Hugging Face. To get access:\n"
    "  1. Log in at https://huggingface.co and open https://huggingface.co/datasets/bdager/CHIRLA\n"
    "  2. Accept the access conditions on that page (approval can take a little while)\n"
    "  3. Create a read token at https://huggingface.co/settings/tokens\n"
    "  4. export HF_TOKEN=hf_... and run this script again\n"
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Download a subset of CHIRLA (gated, needs HF_TOKEN).")
    p.add_argument("--out", default="data/chirla", help="destination folder")
    p.add_argument("--scenario", default="long_term", help="sub-folder of benchmark/reid to use, for example long_term")
    p.add_argument("--max-identities", type=int, default=20)
    p.add_argument("--max-images-per-session", type=int, default=3)
    p.add_argument("--min-sessions", type=int, default=2, help="keep identities seen in at least this many sessions")
    p.add_argument("--include-annotations", action="store_true", help="also download annotation files (json, csv, txt)")
    p.add_argument("--include-videos", action="store_true", help="also download raw videos (large)")
    p.add_argument("--max-videos", type=int, default=2)
    p.add_argument("--export-market", action="store_true", help="write a Market-1501 style folder for the Re-ID suite")
    p.add_argument("--dry-run", action="store_true", help="list what would be downloaded without downloading")
    return p.parse_args(argv)


def select_crops(files: list[str], scenario: str, max_ids: int, per_session: int, min_sessions: int) -> list[tuple[str, int, str, int]]:
    """Choose crops deterministically. Returns (path, person id, session, frame) tuples."""
    by_pid: dict[int, dict[str, list[tuple[str, int]]]] = defaultdict(lambda: defaultdict(list))
    for f in files:
        if "/reid/" not in f or f"/{scenario}/" not in f:
            continue
        m = CROP_RE.search(f)
        if not m:
            continue
        _cam, session, pid, frame = m.group(1), m.group(2), int(m.group(3)), int(m.group(4))
        by_pid[pid][session].append((f, frame))
    chosen = []
    eligible = sorted(pid for pid, sessions in by_pid.items() if len(sessions) >= min_sessions)
    for pid in eligible[:max_ids]:
        for session in sorted(by_pid[pid]):
            crops = sorted(by_pid[pid][session], key=lambda x: x[1])
            step = max(1, len(crops) // max(1, per_session))
            for path, frame in crops[::step][:per_session]:
                chosen.append((path, pid, session, frame))
    return chosen


def local_path(out: Path, repo_path: str) -> Path:
    """Where a repository file is saved. CHIRLA session folders carry clock times such as
    11:14:25, and Windows does not allow colons in file names, so they become hyphens."""
    return out / repo_path.replace(":", "-")


def fetch_file(fs, repo_path: str, out: Path) -> Path:
    """Copy one file from the dataset repository. Files already on disk are not fetched again."""
    dest = local_path(out, repo_path)
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + ".part")
    with fs.open(f"datasets/{REPO}/{repo_path}", "rb") as src, tmp.open("wb") as dst:
        shutil.copyfileobj(src, dst)
    tmp.replace(dest)
    return dest


def export_market(crops: list[tuple[str, int, str, int]], local: dict[str, Path], out: Path) -> tuple[int, int]:
    """Gallery: every crop. Query: crops from each identity's later sessions. Sessions act as cameras."""
    root = out / "reid_market_format"
    if root.exists():
        shutil.rmtree(root)
    (root / "query").mkdir(parents=True)
    (root / "gallery").mkdir(parents=True)
    sessions_by_pid: dict[int, list[str]] = defaultdict(list)
    for _p, pid, session, _f in crops:
        if session not in sessions_by_pid[pid]:
            sessions_by_pid[pid].append(session)
    all_sessions = sorted({s for _p, _pid, s, _f in crops})
    session_idx = {s: i + 1 for i, s in enumerate(all_sessions)}
    nq = ng = 0
    for path, pid, session, frame in crops:
        src = local.get(path)
        if src is None or not src.exists():
            continue
        name = f"{pid:04d}_c{session_idx[session]}s1_{frame:06d}_00{src.suffix.lower()}"
        first = sorted(sessions_by_pid[pid])[0]
        if session != first:
            shutil.copy2(src, root / "query" / name)
            nq += 1
        shutil.copy2(src, root / "gallery" / name)
        ng += 1
    (root / "README.txt").write_text(
        "Market-1501 style export of CHIRLA. The camera number in each file name is the session index, "
        "so the same-camera rule removes same-session matches and only cross-session retrieval is scored.\n"
    )
    return nq, ng


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if not token:
        print("HF_TOKEN is not set.\n" + GUIDANCE, file=sys.stderr)
        return 2
    try:
        from huggingface_hub import HfApi, HfFileSystem
        from huggingface_hub.errors import GatedRepoError, HfHubHTTPError, RepositoryNotFoundError
    except ImportError:
        print("huggingface_hub is not installed. Run: pip install huggingface_hub (or pip install -e '.[data]')", file=sys.stderr)
        return 2

    api = HfApi(token=token)
    try:
        files = api.list_repo_files(REPO, repo_type="dataset")
    except GatedRepoError:
        print("Access to bdager/CHIRLA has not been granted to this token yet.\n" + GUIDANCE, file=sys.stderr)
        return 3
    except RepositoryNotFoundError:
        print("The dataset was not found or the token cannot see it. Check the token and that you accepted the conditions.\n" + GUIDANCE, file=sys.stderr)
        return 3
    except HfHubHTTPError as e:
        status = getattr(getattr(e, "response", None), "status_code", None)
        if status in (401, 403):
            print(f"Hugging Face refused the request (HTTP {status}).\n" + GUIDANCE, file=sys.stderr)
        else:
            print(f"Hugging Face returned an error: {e}", file=sys.stderr)
        return 3
    except Exception as e:  # network blocked, DNS failure, proxy refusal
        print(f"Could not reach huggingface.co ({type(e).__name__}: {e}). Check the network or proxy, "
              "or run this script on Kaggle or the lab workstation and copy data/chirla here.", file=sys.stderr)
        return 4

    crops = select_crops(files, args.scenario, args.max_identities, args.max_images_per_session, args.min_sessions)
    extra = []
    if args.include_annotations:
        extra += [f for f in files if f.lower().endswith((".json", ".csv", ".txt")) and "/reid/" not in f]
    if args.include_videos:
        extra += sorted(f for f in files if f.lower().endswith((".mp4", ".avi")))[: args.max_videos]
    print(f"{len(files)} files in the repository; selected {len(crops)} crops from "
          f"{len({c[1] for c in crops})} identities and {len(extra)} other files.")
    if not crops and not extra:
        print(f"No crops matched scenario '{args.scenario}'. Sample paths:\n  " + "\n  ".join(files[:10]), file=sys.stderr)
        return 5
    if args.dry_run:
        for c in crops[:20]:
            print("  ", c[0])
        return 0

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    local: dict[str, Path] = {}
    fs = HfFileSystem(token=token)
    for i, path in enumerate([c[0] for c in crops] + extra, 1):
        try:
            local[path] = fetch_file(fs, path, out)
        except Exception as e:
            print(f"  failed {path}: {type(e).__name__}: {e}", file=sys.stderr)
        if i % 50 == 0:
            print(f"  {i} files downloaded")
    print(f"Downloaded {len(local)} files into {out}")
    if args.export_market:
        nq, ng = export_market(crops, local, out)
        print(f"Market-style export: {nq} query and {ng} gallery images in {out / 'reid_market_format'}")
    print("Remember to set agreement_on_file: true for chirla in configs/data/public.yaml.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
