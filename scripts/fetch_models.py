"""Download the public local AI models used by the agent and the vision tools into models/.

    python scripts/fetch_models.py              # both models, about 5 GB in total
    python scripts/fetch_models.py --only llm   # just the reasoning model (2.5 GB)
    python scripts/fetch_models.py --only vlm   # just the vision model (2.2 GB)

The files are public Apache 2.0 models from Hugging Face and no account is needed. A download that was interrupted resumes where
it stopped, and a file that is already complete is skipped. Only the Python standard library is used. These models are used by
the Docker services in docker-compose.models.yml. Nothing derived from campus data is sent anywhere by this script.
"""

from __future__ import annotations

import argparse
import sys
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE = "https://huggingface.co/{repo}/resolve/main/{file}"
MODELS = {
    "llm": [("Qwen/Qwen3-4B-GGUF", "Qwen3-4B-Q4_K_M.gguf", "models/qwen3-4b/Qwen3-4B-Q4_K_M.gguf")],
    "vlm": [
        ("ggml-org/Qwen3-VL-2B-Instruct-GGUF", "Qwen3-VL-2B-Instruct-Q8_0.gguf", "models/qwen3-vl-2b/Qwen3-VL-2B-Instruct-Q8_0.gguf"),
        ("ggml-org/Qwen3-VL-2B-Instruct-GGUF", "mmproj-Qwen3-VL-2B-Instruct-Q8_0.gguf", "models/qwen3-vl-2b/mmproj-Qwen3-VL-2B-Instruct-Q8_0.gguf"),
    ],
}
USER_AGENT = "parallax-setup/1.0"


def remote_size(url: str) -> int:
    req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=60) as r:
        return int(r.headers["Content-Length"])


def download(url: str, dest: Path, total: int) -> None:
    """Fetch url into dest, resuming a partial .part file when there is one."""
    part = dest.with_suffix(dest.suffix + ".part")
    have = part.stat().st_size if part.exists() else 0
    headers = {"User-Agent": USER_AGENT}
    if have:
        headers["Range"] = f"bytes={have}-"
    req = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(req, timeout=60) as r:
        if have and r.status != 206:  # the server ignored the range, so start over
            have = 0
        mode = "ab" if have else "wb"
        last = -1
        with open(part, mode) as f:
            while True:
                chunk = r.read(1024 * 1024)
                if not chunk:
                    break
                f.write(chunk)
                have += len(chunk)
                pct = int(100 * have / total) if total else 0
                if pct // 5 != last // 5:
                    last = pct
                    print(f"    {pct}%  ({have / 1e9:.2f} of {total / 1e9:.2f} GB)", flush=True)
    if part.stat().st_size != total:
        raise RuntimeError(f"incomplete download: {part.stat().st_size} of {total} bytes. Run the script again to resume.")
    part.replace(dest)


def fetch(repo: str, file: str, rel_dest: str) -> bool:
    url = BASE.format(repo=repo, file=file)
    dest = ROOT / rel_dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    try:
        total = remote_size(url)
    except (urllib.error.URLError, KeyError, ValueError) as e:
        print(f"  {file}: could not reach Hugging Face ({e}). Check your internet connection and run the script again.")
        return False
    if dest.exists() and dest.stat().st_size == total:
        print(f"  {file}: already complete, skipped")
        return True
    print(f"  {file}: downloading {total / 1e9:.2f} GB")
    try:
        download(url, dest, total)
    except (urllib.error.URLError, OSError, RuntimeError) as e:
        print(f"  {file}: failed ({e}). Run the script again and it will resume.")
        return False
    print(f"  {file}: done")
    return True


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", choices=["llm", "vlm"], help="download just one of the two models")
    args = ap.parse_args()
    groups = [args.only] if args.only else ["llm", "vlm"]
    ok = True
    for g in groups:
        for repo, file, dest in MODELS[g]:
            ok = fetch(repo, file, dest) and ok
    if ok:
        print("\nAll requested models are in models/. Start the servers with: docker compose -f docker-compose.models.yml up -d vlm llm")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
