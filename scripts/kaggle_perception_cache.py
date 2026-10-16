"""Build a site's perception cache on a Kaggle GPU and download it.

The notebook installs Parallax from the private code dataset, mounts the private footage
dataset (``scripts/stage_footage.py`` stages it), points the site's recordings at the mounted
copies, imports the appearance bundle into a fresh registry, and runs
``parallax.perception.cache.build_cache`` with RTMPose and the appearance model on the GPU. The
cache is then used locally by the live pipeline (``perception.cache`` in the site file) and by
``scripts/module2/reid_lab.py``.

    python scripts/kaggle_perception_cache.py --site configs/sites/campus.yaml --appearance-zip bundle.zip
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

INSTALL = r'''import glob, subprocess, sys
EXTRA_PIP = __EXTRA_PIP__
def pip(*a):
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", *a], check=True)
wheel = sorted(glob.glob("/kaggle/input/**/parallax-*.whl", recursive=True))[-1]
pip("--no-deps", wheel)
pip("supervision>=0.20", "python-dotenv", "typer", "tokenizers")
# The newest onnxruntime-gpu needs CUDA 13 and Kaggle has CUDA 12, so it silently ran on the CPU
# (2.7 hours for the campus site). 1.23.2 is the last CUDA 12 build.
try:
    pip("onnxruntime-gpu==1.23.2")
except subprocess.CalledProcessError:
    pip("onnxruntime-gpu")
pip("--no-deps", "rtmlib")
if EXTRA_PIP:
    pip(*EXTRA_PIP)
import onnxruntime as ort
print("parallax from", wheel, "| onnxruntime", ort.__version__, "providers", ort.get_available_providers())'''

BUILD = r'''import glob, json, os, time
from pathlib import Path
import yaml
from parallax.core.bundle import Registry
from parallax.core.config import Settings
from parallax.perception.cache import build_cache

chirla = Path(next(p for p in glob.glob("/kaggle/input/**/chirla", recursive=True) if os.path.isdir(p)))
avenue = next((Path(p) for p in glob.glob("/kaggle/input/**/avenue", recursive=True) if os.path.isdir(p)), None)
# Kaggle unpacks zip files inside an uploaded dataset, so the bundle arrives as a folder with its
# manifest; a zip that survived is accepted too.
bundle_zip = None
if APPEARANCE_KERNEL:
    # A training kernel's output attached as input: its bundle.zip, or the folder Kaggle unpacked.
    kdir = APPEARANCE_KERNEL.split("/")[-1]
    bundle_zip = next((str(Path(p).parent) for p in glob.glob(f"/kaggle/input/**/{kdir}/**/manifest.json", recursive=True)), None)
    bundle_zip = bundle_zip or next(iter(glob.glob(f"/kaggle/input/**/{kdir}/**/*.zip", recursive=True)), None)
    assert bundle_zip, f"no bundle found in the output of {APPEARANCE_KERNEL}"
bundle_zip = bundle_zip or next((str(Path(p).parent) for p in glob.glob("/kaggle/input/**/bundles/**/manifest.json", recursive=True)), None)
bundle_zip = bundle_zip or next(iter(glob.glob("/kaggle/input/**/bundles/**/*.zip", recursive=True)), None)
assert bundle_zip or not REQUIRE_APPEARANCE, "the appearance bundle is not in the footage dataset; the cache would use the histogram stand-in"
import re, shutil


def le2i_recording(src):
    """A Le2i video from the attached public dataset, copied with a sidecar made from its annotation
    file (fall frames, then frame,label,x1,y1,x2,y2 counted from 1), as scripts/le2i_camera.py does."""
    room = re.search(r"le2i/([^/]+)/", src).group(1).replace("home", "Home")
    n = int(re.search(r"video_(\d+)", src).group(1))
    vid = next(iter(glob.glob(f"/kaggle/input/**/{room}/Videos/video ({n}).avi", recursive=True)))
    ann = next(iter(glob.glob(f"/kaggle/input/**/{room}/Annotation_files/video ({n}).txt", recursive=True)))
    dst = Path("/kaggle/working/le2i") / room / Path(src).name
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy(vid, dst)
    frames = {}
    for ln in Path(ann).read_text().splitlines():
        p = ln.strip().split(",")
        if len(p) >= 6:
            f, x1, y1, x2, y2 = int(p[0]), *(int(float(v)) for v in p[2:6])
            if x2 - x1 > 4 and y2 - y1 > 4:
                frames[str(f - 1)] = [{"id": None, "bbox": [x1, y1, x2, y2]}]
    dst.with_suffix(".json").write_text(json.dumps({"frames": frames}))
    return str(dst)


site = yaml.safe_load(SITE_YAML)
for cam in site["cameras"]:
    src = cam["source"]
    if "chirla/videos/" in src:
        cam["source"] = str(chirla / src.split("chirla/videos/", 1)[1])
    elif "le2i/" in src:
        cam["source"] = le2i_recording(src)
    elif avenue is not None:
        cam["source"] = str(avenue / Path(src).name)
missing = [c["source"] for c in site["cameras"] if not os.path.exists(c["source"])]
assert not missing, f"recordings not found on Kaggle: {missing[:3]}"
site["perception"].update({"pose": "rtmpose", "device": "cuda"})
site["store"] = {"url": "sqlite:////kaggle/working/p.db", "evidence_dir": "/kaggle/working/evidence", "eventlog_path": "/kaggle/working/log.jsonl", "artifacts_dir": "/kaggle/working/artifacts"}
settings = Settings(**site)
bdir, version = None, None
if bundle_zip:
    reg = Registry("/kaggle/working/artifacts")
    imp = reg.import_bundle(bundle_zip)
    version = imp["version"]
    bdir = reg.resolve("reid", "appearance", version)
print("appearance bundle", version, "| recordings", len(settings.cameras))
t0 = time.time()
out = build_cache(settings, "/kaggle/working/" + OUT_NAME, bdir, version, log_every=1000)
print("cache", out, round(os.path.getsize(out) / 1e6), "MB in", round(time.time() - t0), "s")'''


def notebook(site_yaml: str, out_name: str, appearance_kernel: str = "", extra_pip: list[str] | None = None) -> dict:
    def cell(src: str) -> dict:
        return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": src.splitlines(keepends=True)}

    params = f"SITE_YAML = r'''\n{site_yaml}\n'''\nOUT_NAME = {json.dumps(out_name)}\nREQUIRE_APPEARANCE = True\nAPPEARANCE_KERNEL = {json.dumps(appearance_kernel)}"
    return {
        "cells": [cell(INSTALL.replace("__EXTRA_PIP__", json.dumps(extra_pip or []))), cell(params), cell(BUILD)],
        "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "language_info": {"name": "python"}},
        "nbformat": 4,
        "nbformat_minor": 5,
    }


def main(argv: list[str] | None = None) -> int:
    from parallax.pipelines.training import kaggle as kg

    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--site", default="configs/sites/campus.yaml")
    ap.add_argument("--slug", default="tamkeensara/parallax-perception-cache")
    ap.add_argument("--footage", default="tamkeensara/parallax-campus-footage")
    ap.add_argument("--code", default="tamkeensara/parallax-code")
    ap.add_argument("--out-dir", default="runs/perception_cache")
    ap.add_argument("--appearance-kernel", default="", help="training kernel whose output bundle to use, instead of the one in the footage dataset")
    ap.add_argument("--fallback-detector", default="", help="detector for cameras without ground-truth boxes, for example rfdetr")
    ap.add_argument("--skip-cameras", nargs="*", default=[], help="cameras to leave out, for example ones cached on the laptop and merged later")
    ap.add_argument("--no-wait", action="store_true")
    args = ap.parse_args(argv)

    site_yaml = Path(args.site).read_text()
    if args.skip_cameras:
        site = yaml.safe_load(site_yaml)
        site["cameras"] = [c for c in site["cameras"] if c["camera_id"] not in args.skip_cameras]
        site_yaml = yaml.safe_dump(site, sort_keys=False)
    extra_pip = []
    if args.fallback_detector:
        site = yaml.safe_load(site_yaml)
        site["perception"]["fallback_detector"] = args.fallback_detector
        site_yaml = yaml.safe_dump(site, sort_keys=False)
        extra_pip = ["rfdetr"] if args.fallback_detector == "rfdetr" else []
    name = yaml.safe_load(site_yaml)["site"]
    out_name = f"{name}_cache.pkl"
    folder = Path("runs/kaggle") / args.slug.replace("/", "__") / "push"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "notebook.ipynb").write_text(json.dumps(notebook(site_yaml, out_name, args.appearance_kernel, extra_pip), indent=1))
    kernels = [args.appearance_kernel] if args.appearance_kernel else []
    sources = [args.footage, args.code] + (["tuyenldvn/falldataset-imvia"] if "le2i/" in site_yaml else [])
    meta = kg.build_metadata(args.slug, dataset_sources=sources, kernel_sources=kernels, enable_gpu=True, enable_internet=True)
    meta["code_file"] = "notebook.ipynb"
    (folder / "kernel-metadata.json").write_text(json.dumps(meta, indent=2))
    cli = kg.KaggleCLI()
    print(cli.run("kernels", "push", "-p", str(folder)).strip())
    if args.no_wait:
        return 0
    kg.wait(args.slug, poll_seconds=60, on_status=lambda s, t: print(f"[{t / 60:6.1f} min] status: {s}", flush=True))
    out = Path(args.out_dir)
    kg.download(args.slug, out, cli)
    print("downloaded:", sorted(p.name for p in out.iterdir()))
    return 0


if __name__ == "__main__":
    sys.exit(main())
