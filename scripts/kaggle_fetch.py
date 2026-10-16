"""Download one output file of a Kaggle kernel, resuming after dropped connections.

``kaggle kernels output`` restarts from zero when the connection breaks, and large files (the
perception cache, model bundles) rarely survive one attempt on a weak link. The file's download
link is a short-lived signed URL, so each attempt asks Kaggle for a fresh link and continues from
the bytes already on disk.

    python scripts/kaggle_fetch.py tamkeensara/parallax-perception-cache campus_cache.pkl runs/perception_cache/trained/campus_cache.pkl
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import requests


def signed_url(kernel: str, file_name: str) -> str:
    from kaggle.api.kaggle_api_extended import KaggleApi
    from kagglesdk.kernels.types.kernels_api_service import ApiListKernelSessionOutputRequest

    owner, slug = kernel.split("/", 1)
    api = KaggleApi()
    api.authenticate()
    with api.build_kaggle_client() as client:
        req = ApiListKernelSessionOutputRequest()
        req.user_name, req.kernel_slug, req.page_size = owner, slug, 100
        for f in client.kernels.kernels_api_client.list_kernel_session_output(req).files:
            if f.file_name == file_name or f.file_name.endswith("/" + file_name):
                return f.url
    raise SystemExit(f"{kernel} has no output file named {file_name}")


def fetch(kernel: str, file_name: str, out: Path, attempts: int = 60) -> Path:
    out.parent.mkdir(parents=True, exist_ok=True)
    part = out.with_suffix(out.suffix + ".part")
    for attempt in range(1, attempts + 1):
        have = part.stat().st_size if part.exists() else 0
        try:
            headers = {"Range": f"bytes={have}-"} if have else {}
            with requests.get(signed_url(kernel, file_name), headers=headers, stream=True, timeout=60) as r:
                if r.status_code == 416:
                    break
                r.raise_for_status()
                if have and r.status_code != 206:
                    have = 0  # the server ignored the range, so start over
                total = have + int(r.headers.get("Content-Length", 0))
                with open(part, "ab" if have else "wb") as fh:
                    for chunk in r.iter_content(1 << 20):
                        fh.write(chunk)
            if part.stat().st_size >= total:
                break
        except (requests.RequestException, OSError) as e:
            print(f"attempt {attempt}: {type(e).__name__} at {part.stat().st_size if part.exists() else 0:,} bytes, resuming", flush=True)
            time.sleep(min(30, 2 * attempt))
    else:
        raise SystemExit(f"gave up after {attempts} attempts; {part} holds the partial download")
    part.replace(out)
    print(f"{out} ({out.stat().st_size:,} bytes)")
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("kernel", help="owner/kernel-slug")
    ap.add_argument("file", help="output file name, for example bundle.zip")
    ap.add_argument("out", help="where to save it")
    a = ap.parse_args(argv)
    fetch(a.kernel, a.file, Path(a.out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
