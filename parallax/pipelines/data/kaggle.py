"""Push a dataset release to Kaggle as a dataset.

This wraps the official ``kaggle`` command line tool through ``subprocess`` rather than
importing its Python package, because the CLI is what a person would run by hand and its
behaviour is documented and stable. The release folder gets a generated
``dataset-metadata.json``; then ``kaggle datasets status`` decides between
``kaggle datasets create`` (first upload) and ``kaggle datasets version`` (a new version).

Datasets are created private. A public upload is refused unless the release says every
admitted source allows ``public_release``, because campus footage of people and research-only
public datasets must not be re-hosted publicly by accident.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
from pathlib import Path
from typing import Any, Optional


class KaggleError(RuntimeError):
    pass


SLUG_RE = re.compile(r"^[A-Za-z0-9_-]+/[a-z0-9][a-z0-9-]{1,48}[a-z0-9]$")


def _credentials_present() -> bool:
    if os.environ.get("KAGGLE_USERNAME") and os.environ.get("KAGGLE_KEY"):
        return True
    if os.environ.get("KAGGLE_API_TOKEN"):
        return True
    cfg_dir = Path(os.environ.get("KAGGLE_CONFIG_DIR", Path.home() / ".kaggle"))
    return (cfg_dir / "kaggle.json").exists() or (cfg_dir / "access_token").exists()


def check_kaggle_ready() -> str:
    exe = shutil.which("kaggle")
    if not exe:
        raise KaggleError(
            "The kaggle command line tool is not installed. Run: pip install kaggle "
            "(or pip install -e '.[data]'), then try again."
        )
    if not _credentials_present():
        raise KaggleError(
            "No Kaggle credentials found. Create an API token at https://www.kaggle.com/settings "
            "(section API, 'Create New Token'), save kaggle.json to ~/.kaggle/kaggle.json with mode 600, "
            "or export KAGGLE_USERNAME and KAGGLE_KEY."
        )
    return exe


def write_metadata(release_dir: Path, slug: str, title: Optional[str] = None, licence: str = "other") -> Path:
    release = json.loads((release_dir / "release.json").read_text()) if (release_dir / "release.json").exists() else {}
    title = (title or release.get("name") or slug.split("/", 1)[1]).replace("_", " ")
    title = title.strip()[:50]
    if len(title) < 6:
        title = f"{title} dataset".strip()  # Kaggle requires 6 to 50 characters
    meta = {
        "title": title,
        "id": slug,
        "licenses": [{"name": licence}],
        "subtitle": f"Parallax data release {release.get('release_id', '')}".strip()[:80],
        "description": (release_dir / "datasheet.md").read_text() if (release_dir / "datasheet.md").exists() else "",
        "keywords": ["computer vision", "video"],
    }
    path = release_dir / "dataset-metadata.json"
    path.write_text(json.dumps(meta, indent=2))
    return path


def _run(cmd: list[str]) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, capture_output=True, text=True, timeout=3600)


def push_release(release_dir: str | Path, slug: str, public: bool = False, message: Optional[str] = None,
                 licence: str = "other", ctx: Any = None) -> dict[str, Any]:
    release_dir = Path(release_dir)
    if not (release_dir / "release.json").exists():
        raise KaggleError(f"{release_dir} is not a release folder (no release.json). Run 'parallax data run' first.")
    if not SLUG_RE.match(slug):
        raise KaggleError(f"slug '{slug}' must look like 'username/dataset-name' (lowercase letters, digits and hyphens, 3 to 50 characters)")
    release = json.loads((release_dir / "release.json").read_text())
    if public and not release.get("allows_public_release"):
        raise KaggleError(
            "Refusing a public upload: at least one admitted source does not list 'public_release' among its allowed uses. "
            "Push privately (the default) or fix the consent and licence terms in the manifest."
        )
    exe = check_kaggle_ready()
    write_metadata(release_dir, slug, release.get("name"), licence)
    status = _run([exe, "datasets", "status", slug])
    exists = status.returncode == 0 and "not found" not in (status.stdout + status.stderr).lower()
    msg = message or f"Release {release.get('release_id', '')}"
    if exists:
        cmd = [exe, "datasets", "version", "-p", str(release_dir), "-m", msg, "--dir-mode", "zip"]
    else:
        cmd = [exe, "datasets", "create", "-p", str(release_dir), "--dir-mode", "zip"]
        if public:
            cmd.append("--public")
    r = _run(cmd)
    if r.returncode != 0:
        out = (r.stderr or r.stdout).strip()
        hint = ""
        if "401" in out or "Unauthorized" in out:
            hint = " Your credentials were rejected; create a fresh token at https://www.kaggle.com/settings."
        elif "403" in out:
            hint = " Kaggle refused the request; check that the slug's owner matches your username."
        raise KaggleError(f"'{' '.join(cmd[:3])}' failed: {out}.{hint}")
    result = {"slug": slug, "action": "version" if exists else "create", "public": bool(public and not exists),
              "release_id": release.get("release_id"), "output": r.stdout.strip()}
    if ctx is not None:
        ctx.log.append("data.push_kaggle", "data_pipeline", result)
    return result
