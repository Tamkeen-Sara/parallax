"""Pack the files that are not in GitHub, and unpack them on a teammate's laptop.

On your machine (the sender), after the project is set up:

    python scripts/share_pack.py pack --out D:/share                  # site files, timetable CSVs and the 4 production model bundles
    python scripts/share_pack.py pack --out D:/share --with-footage   # also the real campus clip (data/Footage)

Send the whole output folder through a private channel (a shared drive or a USB stick, never GitHub). The folder holds
SHARE_MANIFEST.json with a hash for every file.

On the teammate's laptop, with the virtual environment activated and the repository cloned and set up:

    python scripts/share_pack.py unpack D:/share

Unpacking checks every hash first, only writes to places on a fixed allowlist inside the repository, and installs the
model bundles into artifacts/ and promotes them. The bundles are checked against their own manifests, and the evaluation gate is
skipped because it needs public datasets that a new laptop does not have yet.

What is packed is private: real campus file names and, with --with-footage, real footage of people. Keep it on your
own machine. Never commit it. Never upload it to Kaggle or Hugging Face.
"""

from __future__ import annotations

import argparse
import datetime as dt
import fnmatch
import hashlib
import json
import shutil
import sys
import tempfile
import zipfile
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = "SHARE_MANIFEST.json"
PRIVATE_ZIP, BUNDLES_ZIP, FOOTAGE_ZIP = "private_files.zip", "bundles.zip", "campus_footage.zip"
# Paths (relative to the repository root, with forward slashes) that unpack is allowed to write for each zip.
PRIVATE_PATTERNS = ["configs/sites/campus_real*.yaml", "configs/timetable/seecs_*.csv"]
FOOTAGE_PATTERNS = ["data/Footage/*"]
BIG_FILE = 1_000_000


class PackError(RuntimeError):
    pass


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def safe_member(name: str, patterns: list[str]) -> str:
    """Return the member name if it is a plain relative path that matches an allowed pattern, otherwise raise."""
    p = PurePosixPath(name.replace("\\", "/"))
    if p.is_absolute() or ".." in p.parts or not p.parts:
        raise PackError(f"refusing unsafe path in the archive: {name}")
    posix = p.as_posix()
    if not any(fnmatch.fnmatch(posix, pat) for pat in patterns):
        raise PackError(f"refusing a path that is not on the allowlist: {name}")
    return posix


def add_file(zf: zipfile.ZipFile, path: Path, arcname: str) -> None:
    # Weights and video do not compress, so they are stored as they are, which is much faster.
    zf.write(path, arcname, compress_type=zipfile.ZIP_STORED if path.stat().st_size > BIG_FILE else zipfile.ZIP_DEFLATED)


def production_bundle_dirs(root: Path) -> list[tuple[str, str, Path]]:
    reg = root / "artifacts" / "registry.json"
    if not reg.exists():
        return []
    entries = json.loads(reg.read_text(encoding="utf-8")).get("entries", {})
    out = []
    for key, entry in sorted(entries.items()):
        version = entry.get("production")
        if version:
            rel = entry["versions"][version]["path"].replace("\\", "/")
            out.append((key, version, root / "artifacts" / rel))
    return out


def pack(root: Path, out: Path, with_footage: bool = False) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    files: list[dict] = []

    private = [p for pat in PRIVATE_PATTERNS for p in sorted(root.glob(pat))]
    if private:
        with zipfile.ZipFile(out / PRIVATE_ZIP, "w") as zf:
            for p in private:
                add_file(zf, p, p.relative_to(root).as_posix())
        files.append(PRIVATE_ZIP)
    bundles = production_bundle_dirs(root)
    if bundles:
        with zipfile.ZipFile(out / BUNDLES_ZIP, "w") as zf:
            for key, version, folder in bundles:
                if not folder.exists():
                    raise PackError(f"bundle folder is missing: {folder}")
                top = f"{key.replace('/', '__')}__{version}"
                for p in sorted(folder.rglob("*")):
                    if p.is_file() and "__pycache__" not in p.parts:
                        add_file(zf, p, f"{top}/{p.relative_to(folder).as_posix()}")
        files.append(BUNDLES_ZIP)
    if with_footage:
        clips = sorted(p for p in (root / "data" / "Footage").glob("*") if p.is_file()) if (root / "data" / "Footage").exists() else []
        if not clips:
            raise PackError("--with-footage was given but data/Footage has no files")
        with zipfile.ZipFile(out / FOOTAGE_ZIP, "w") as zf:
            for p in clips:
                add_file(zf, p, p.relative_to(root).as_posix())
        files.append(FOOTAGE_ZIP)
    if not files:
        raise PackError("nothing to pack: no campus site files, no production bundles and no footage were found")

    manifest = {
        "created": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "warning": "Private files. Never commit, never upload to a public or external service.",
        "files": [{"name": n, "bytes": (out / n).stat().st_size, "sha256": sha256(out / n)} for n in files],
        "bundles": [{"key": k, "version": v} for k, v, _ in bundles],
    }
    (out / MANIFEST).write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def verify(pack_dir: Path) -> dict:
    mf = pack_dir / MANIFEST
    if not mf.exists():
        raise PackError(f"{MANIFEST} not found in {pack_dir}. Point to the folder that was sent to you.")
    manifest = json.loads(mf.read_text(encoding="utf-8"))
    for item in manifest["files"]:
        path = pack_dir / item["name"]
        if not path.exists():
            raise PackError(f"{item['name']} is listed in the manifest but is missing from the folder")
        if sha256(path) != item["sha256"]:
            raise PackError(f"{item['name']} is damaged or was changed (hash mismatch). Ask for it to be sent again.")
    return manifest


def extract_allowed(zip_path: Path, root: Path, patterns: list[str]) -> list[str]:
    written = []
    with zipfile.ZipFile(zip_path) as zf:
        names = [i.filename for i in zf.infolist() if not i.is_dir()]
        checked = {n: safe_member(n, patterns) for n in names}  # check every name before writing any file
        for name, rel in checked.items():
            dest = root / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(name) as src, open(dest, "wb") as dst:
                shutil.copyfileobj(src, dst)
            written.append(rel)
    return written


def install_bundles(zip_path: Path, root: Path) -> list[str]:
    try:
        from parallax.core.bundle import Registry
    except ImportError as e:
        raise PackError("the parallax package is not importable. Activate the virtual environment first (see docs/SETUP.md).") from e
    reg = Registry(root / "artifacts")
    installed = []
    with tempfile.TemporaryDirectory(prefix="share_bundles_") as tmp:
        with zipfile.ZipFile(zip_path) as zf:
            for i in zf.infolist():
                p = PurePosixPath(i.filename.replace("\\", "/"))
                if p.is_absolute() or ".." in p.parts:
                    raise PackError(f"refusing unsafe path in the archive: {i.filename}")
            zf.extractall(tmp)
        for folder in sorted(p for p in Path(tmp).iterdir() if p.is_dir()):
            res = reg.import_bundle(folder, note="installed from a share pack; evaluation gate skipped, files checked against the manifest")
            module, component = res["key"].split("/")
            reg.promote(module, component, res["version"])
            installed.append(f"{res['key']} {res['version']}")
    return installed


def unpack(root: Path, pack_dir: Path) -> dict:
    manifest = verify(pack_dir)
    names = {f["name"] for f in manifest["files"]}
    report: dict = {"private": [], "footage": [], "bundles": []}
    if PRIVATE_ZIP in names:
        report["private"] = extract_allowed(pack_dir / PRIVATE_ZIP, root, PRIVATE_PATTERNS)
    if FOOTAGE_ZIP in names:
        report["footage"] = extract_allowed(pack_dir / FOOTAGE_ZIP, root, FOOTAGE_PATTERNS)
    if BUNDLES_ZIP in names:
        report["bundles"] = install_bundles(pack_dir / BUNDLES_ZIP, root)
    return report


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("pack", help="make the share folder on the sender's machine")
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--with-footage", action="store_true", help="also include the real campus clip in data/Footage (large)")
    u = sub.add_parser("unpack", help="install a share folder on a teammate's laptop")
    u.add_argument("folder", type=Path)
    args = ap.parse_args()
    try:
        if args.cmd == "pack":
            m = pack(ROOT, args.out, args.with_footage)
            print(f"Packed {len(m['files'])} file(s) into {args.out}:")
            for f in m["files"]:
                print(f"  {f['name']}  {f['bytes'] / 1e6:.1f} MB")
            print("Send the whole folder through a private channel. Never commit it or upload it to a public service.")
        else:
            r = unpack(ROOT, args.folder)
            print(f"Installed {len(r['private'])} private file(s), {len(r['footage'])} footage file(s) and {len(r['bundles'])} bundle(s).")
            for b in r["bundles"]:
                print(f"  bundle {b} is now in production")
    except PackError as e:
        print(f"Error: {e}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
