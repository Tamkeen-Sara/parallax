"""Build a site's perception cache on a Kaggle GPU and download it.

The notebook installs Parallax from the code dataset, mounts the footage (the private public-data
footage dataset for CHIRLA, Avenue and Le2i, or the output of the ``meva-site-a`` run for MEVA
site A), points the site's recordings at the mounted copies, imports the appearance bundle into a
fresh registry, and runs ``parallax.perception.cache.build_cache`` with RF-DETR or the site's
detector, ByteTrack, RTMPose and the appearance model on the GPU. ``--channels siglip face`` adds
SigLIP 2 person embeddings and YuNet plus SFace face records; ``--proxies`` writes a reduced display
copy of each recording, so the laptop replays the site from the cache and the proxies without the
original videos. The cache is then used locally by the live pipeline (``perception.cache`` in the
site file) and by ``scripts/module2/reid_lab.py``. Public data only: a campus site is refused.

    python scripts/kaggle_perception_cache.py --site configs/sites/chirla.yaml --appearance-kernel owner/train-kernel
    python scripts/kaggle_perception_cache.py --site configs/sites/meva_a.yaml --kernels owner/meva-site-a \
        --appearance-kernel owner/train-kernel --footage "" --channels siglip face --proxies --fallback-detector rfdetr
"""

from __future__ import annotations

import argparse
import json
import shutil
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
# supervision 0.31 removed ByteTrack, and the tracker then falls back to IoU matching, which swaps
# identities far more often; the pin matches pyproject.toml and is applied again after any extra.
SUPERVISION = "supervision>=0.20,<0.31"
pip(SUPERVISION, "python-dotenv", "typer", "tokenizers")
# The newest onnxruntime-gpu needs CUDA 13 and Kaggle has CUDA 12, so it silently ran on the CPU
# (2.7 hours for the campus site). 1.23.2 is the last CUDA 12 build.
try:
    pip("onnxruntime-gpu==1.23.2")
except subprocess.CalledProcessError:
    pip("onnxruntime-gpu")
pip("--no-deps", "rtmlib")
if EXTRA_PIP:
    pip(*EXTRA_PIP)
    pip(SUPERVISION)
import supervision as sv
assert hasattr(sv, "ByteTrack"), f"supervision {sv.__version__} has no ByteTrack; the cache would use the IoU tracker"
import onnxruntime as ort
# onnxruntime-gpu needs cuDNN 9, which the Kaggle image ships only inside the PyTorch pip packages.
# preload_dlls loads it from there; without it RTMPose and the appearance model silently ran on the
# CPU (21 minutes for 10 minutes of two cameras), so the build cell checks a real session below.
if hasattr(ort, "preload_dlls"):
    ort.preload_dlls()
print("parallax from", wheel, "| onnxruntime", ort.__version__, "providers", ort.get_available_providers())'''

BUILD = r'''import glob, json, os, time
from pathlib import Path
import yaml
from parallax.core.bundle import Registry
from parallax.core.config import Settings
from parallax.perception.cache import build_cache

chirla = next((Path(p) for p in glob.glob("/kaggle/input/**/chirla", recursive=True) if os.path.isdir(p)), None)
# MEVA site A: the videos are in the output of the meva-site-a run, attached as a kernel source.
meva = {Path(p).stem: p for p in glob.glob("/kaggle/input/**/meva_a/videos/**/*.avi", recursive=True)}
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
if "site_id" in site:  # newer site files name the site site_id; Settings calls it site
    site["site"] = site.pop("site_id")
for cam in site["cameras"]:
    src = cam["source"]
    if "meva_a/" in src:
        cam["source"] = meva.get(Path(src).stem, src)
    elif "chirla/videos/" in src:
        cam["source"] = str(chirla / src.split("chirla/videos/", 1)[1])
    elif "le2i/" in src:
        cam["source"] = le2i_recording(src)
    elif avenue is not None:
        cam["source"] = str(avenue / Path(src).name)
missing = [c["source"] for c in site["cameras"] if not os.path.exists(c["source"])]
assert not missing, f"recordings not found on Kaggle: {missing[:3]}"
site["perception"].update({"pose": "rtmpose", "device": "cuda"})
site["perception"].pop("cache", None)
site["store"] = {"url": "sqlite:////kaggle/working/p.db", "evidence_dir": "/kaggle/working/evidence", "eventlog_path": "/kaggle/working/log.jsonl", "artifacts_dir": "/kaggle/working/artifacts"}
settings = Settings(**site)
bdir, version = None, None
if bundle_zip:
    reg = Registry("/kaggle/working/artifacts")
    imp = reg.import_bundle(bundle_zip)
    version = imp["version"]
    bdir = reg.resolve("reid", "appearance", version)
print("appearance bundle", version, "| recordings", len(settings.cameras))
if bdir is not None:
    import onnxruntime as ort
    onnx_file = next(f for f in json.loads((Path(bdir) / "manifest.json").read_text())["files"] if f.endswith(".onnx"))
    used = ort.InferenceSession(str(Path(bdir) / onnx_file), providers=["CUDAExecutionProvider", "CPUExecutionProvider"]).get_providers()
    print("appearance session providers", used)
    assert "CUDAExecutionProvider" in used, "onnxruntime cannot use the GPU; the cache would take hours on the CPU"
from parallax.perception.channels import build_channels
channels = build_channels(CHANNELS, "/kaggle/tmp/channel_models", device="cuda", every_s=CHANNEL_EVERY_S)
print("channels", [(c.name, c.model) for c in channels], "| proxies", bool(PROXIES))
t0 = time.time()
out = build_cache(settings, "/kaggle/working/" + OUT_NAME, bdir, version, log_every=1000,
                  proxy_dir="/kaggle/working/proxy" if PROXIES else None, proxy_width=PROXY_WIDTH, channels=channels)
print("cache", out, round(os.path.getsize(out) / 1e6), "MB in", round(time.time() - t0), "s")'''


# Re-embed mode: the detections, tracks and poses of an existing cache are kept and only the appearance
# vectors are recomputed with the bundle. Used to replace a cache made with a contaminated model.
REEMBED_TAIL = r'''import importlib.util, subprocess, sys
old_cache = next(iter(glob.glob("/kaggle/input/**/campus_cache_old.pkl", recursive=True)))
script = next(iter(glob.glob("/kaggle/input/**/reembed_cache.py", recursive=True)))
onnx_file = next(f for f in json.loads((Path(bdir) / "manifest.json").read_text())["files"] if f.endswith(".onnx"))
# onnxruntime-gpu 1.23.2 crashes (segmentation fault inside a run call) on the current Kaggle image, even with the
# CPU provider, because its CUDA libraries are not there. The re-embed does not need a GPU for an hour of work on
# 57 thousand crops, so the CPU build of onnxruntime replaces it for this kernel and the run is stable.
subprocess.run([sys.executable, "-m", "pip", "uninstall", "-y", "onnxruntime-gpu"], check=False)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--force-reinstall", "--no-deps", "onnxruntime==1.22.1"], check=True)
gpu_ok = False
print("onnxruntime CPU build installed for the re-embed", flush=True)
# Installing supervision pulls in the full opencv-python next to the headless build Kaggle ships. Two copies of
# cv2 in one environment corrupt memory and crash video decoding (a segmentation fault in cv2.read), so only the
# headless build is kept.
subprocess.run([sys.executable, "-m", "pip", "uninstall", "-y", "opencv-python", "opencv-contrib-python", "opencv-python-headless"], check=False)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-deps", "opencv-python-headless==4.11.0.86"], check=True)
# The re-embed runs as a child process, so a crash shows its own error text instead of a dead notebook kernel.
site_file = "/kaggle/working/site.yaml"
Path(site_file).write_text(yaml.safe_dump(site))
cmd = [sys.executable, "-X", "faulthandler", "-u", script, "--site", site_file, "--cache", old_cache, "--bundle", str(bdir), "--out", "/kaggle/working/" + OUT_NAME]
# The CUDA provider crashed a child process on this image even after the probe passed, so the CPU is used on purpose:
# 57 thousand crops are an hour or so on four cores, and a crash costs more.
cmd.append("--cpu")
t0 = time.time()
proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
print(proc.stdout[-6000:])
assert proc.returncode == 0, f"re-embed failed with code {proc.returncode}"
out = "/kaggle/working/" + OUT_NAME
print("cache", out, round(os.path.getsize(out) / 1e6), "MB in", round(time.time() - t0), "s")'''


def _build_cell(reembed: bool) -> str:
    if not reembed:
        return BUILD
    head, sep, _ = BUILD.partition("t0 = time.time()\nout = build_cache(")
    assert sep, "BUILD changed: the re-embed cell is cut at its build_cache call"
    return head + REEMBED_TAIL


def notebook(site_yaml: str, out_name: str, appearance_kernel: str = "", extra_pip: list[str] | None = None, reembed: bool = False,
             channels: list[str] | None = None, proxies: bool = False, proxy_width: int = 960, channel_every_s: float = 1.0) -> dict:
    def cell(src: str) -> dict:
        return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": src.splitlines(keepends=True)}

    params = (f"SITE_YAML = r'''\n{site_yaml}\n'''\nOUT_NAME = {json.dumps(out_name)}\nREQUIRE_APPEARANCE = True\n"
              f"APPEARANCE_KERNEL = {json.dumps(appearance_kernel)}\nCHANNELS = {json.dumps(channels or [])}\n"
              f"CHANNEL_EVERY_S = {float(channel_every_s)!r}\nPROXIES = {bool(proxies)!r}\nPROXY_WIDTH = {int(proxy_width)}")
    return {
        "cells": [cell(INSTALL.replace("__EXTRA_PIP__", json.dumps(extra_pip or []))), cell(params), cell(_build_cell(reembed))],
        "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "language_info": {"name": "python"}},
        "nbformat": 4,
        "nbformat_minor": 5,
    }


def first_recordings(site_yaml: str, n: int) -> str:
    """The site with only its first ``n`` recordings in time order, for a smoke run."""
    site = yaml.safe_load(site_yaml)
    site["cameras"] = sorted(site["cameras"], key=lambda c: str(c.get("start_time", "")))[:n]
    return yaml.safe_dump(site, sort_keys=False)


def cli_for_stage():
    from parallax.pipelines.training import kaggle as kg

    return kg.KaggleCLI()


def main(argv: list[str] | None = None) -> int:
    from parallax.pipelines.training import kaggle_runner as kr

    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--site", default="configs/sites/campus.yaml")
    ap.add_argument("--slug", default="", help="owner/kernel; by default <you>/perception-cache-<site>")
    ap.add_argument("--footage", default="tamkeensara/parallax-campus-footage", help="dataset with the public footage; empty for none")
    ap.add_argument("--code", default="", help="code dataset; by default <you>/parallax-code, rebuilt from the HEAD commit")
    ap.add_argument("--out-dir", default="", help="by default runs/kaggle/<kernel name>")
    ap.add_argument("--appearance-kernel", default="", help="training kernel whose output bundle to use, instead of the one in the footage dataset")
    ap.add_argument("--kernels", nargs="*", default=[], help="outputs of other runs to attach, for example owner/meva-site-a")
    ap.add_argument("--fallback-detector", default="", help="detector for cameras without ground-truth boxes, for example rfdetr")
    ap.add_argument("--skip-cameras", nargs="*", default=[], help="cameras to leave out, for example ones cached on the laptop and merged later")
    ap.add_argument("--max-recordings", type=int, default=0, help="only the first N recordings in time order, for a smoke run")
    ap.add_argument("--day", default="", help="only the recordings of one day (YYYY-MM-DD), to split a site over parallel runs")
    ap.add_argument("--channels", nargs="*", default=[], help="extra per-person channels: siglip, face")
    ap.add_argument("--channel-every-s", type=float, default=1.0, help="seconds between two looks of a channel at one track")
    ap.add_argument("--proxies", action="store_true", help="also write display proxies, so the laptop replays without the original videos")
    ap.add_argument("--proxy-width", type=int, default=960)
    ap.add_argument("--no-wait", action="store_true", help="only write the notebook, do not push it")
    ap.add_argument("--reembed-cache", default="", help="existing cache to re-embed with the bundle, keeping its detections and poses (public data only)")
    ap.add_argument("--reembed-dataset", default="tamkeensara/parallax-chirla-cache-old", help="private dataset that carries the old cache and the script")
    args = ap.parse_args(argv)

    site_yaml = Path(args.site).read_text(encoding="utf-8")
    site = yaml.safe_load(site_yaml)
    if site.get("data_class", "campus") != "public":
        raise SystemExit("refusing: the cache is built on Kaggle, so the site must be data_class: public; campus data stays on the lab workstation")
    if args.skip_cameras:
        site["cameras"] = [c for c in site["cameras"] if c["camera_id"] not in args.skip_cameras]
        site_yaml = yaml.safe_dump(site, sort_keys=False)
    if args.day:
        site = yaml.safe_load(site_yaml)
        site["cameras"] = [c for c in site["cameras"] if str(c.get("start_time", "")).startswith(args.day)]
        if not site["cameras"]:
            raise SystemExit(f"no recordings on {args.day}")
        site_yaml = yaml.safe_dump(site, sort_keys=False)
    if args.max_recordings:
        site_yaml = first_recordings(site_yaml, args.max_recordings)
    extra_pip = []
    site = yaml.safe_load(site_yaml)
    if args.fallback_detector:
        site["perception"]["fallback_detector"] = args.fallback_detector
        site_yaml = yaml.safe_dump(site, sort_keys=False)
    if "rfdetr" in (args.fallback_detector, site.get("perception", {}).get("detector")):
        extra_pip = ["rfdetr"]
    name = site.get("site_id") or site.get("site")
    out_name = f"{name}_{args.day}_cache.pkl" if args.day else f"{name}_cache.pkl"
    run_name = kr.kernel_name(f"perception-cache-{name}" + (f"-{args.day}" if args.day else "") + (f"-smoke{args.max_recordings}" if args.max_recordings else ""))
    work = Path(args.out_dir or Path("runs/kaggle") / run_name)
    work.mkdir(parents=True, exist_ok=True)
    nb_path = work / f"{run_name}.ipynb"
    nb_path.write_text(json.dumps(notebook(site_yaml, out_name, args.appearance_kernel, extra_pip, bool(args.reembed_cache),
                                           args.channels, args.proxies, args.proxy_width, args.channel_every_s), indent=1))
    kernels = [*args.kernels, *([args.appearance_kernel] if args.appearance_kernel else [])]
    sources = [d for d in [args.footage] if d] + (["tuyenldvn/falldataset-imvia"] if "le2i/" in site_yaml else [])
    if args.reembed_cache:
        stage = Path("runs/kaggle") / args.reembed_dataset.replace("/", "__") / "data"
        stage.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(args.reembed_cache, stage / "campus_cache_old.pkl")
        shutil.copyfile(ROOT / "scripts" / "module2" / "reembed_cache.py", stage / "reembed_cache.py")
        (stage / "dataset-metadata.json").write_text(json.dumps({"title": args.reembed_dataset.split("/")[1], "id": args.reembed_dataset,
                                                                  "licenses": [{"name": "other"}]}, indent=2))
        stage_cli = cli_for_stage()
        try:
            made = stage_cli.run("datasets", "create", "-p", str(stage)).strip()
        except Exception as e:
            made = str(e)
        print(made)
        if "already in use" in made or "already exists" in made:
            # The dataset exists from an earlier run: upload a new version, so the cache and the script are current.
            print(stage_cli.run("datasets", "version", "-p", str(stage), "-m", "update").strip())
        sources.append(args.reembed_dataset)
    print(f"notebook {nb_path}; datasets {sources}; kernels {kernels}")
    if args.no_wait:
        return 0
    rec = kr.run_notebook(nb_path, datasets=sources, gpu=True, kernel_sources=kernels, file_pattern=r"_cache\.pkl$|\.mp4$",
                          internet=True, out=work, slug=args.slug or None, code_dataset=args.code or None,
                          on_status=lambda st, t: print(f"[{t / 60:6.1f} min] {st}", flush=True))
    print(f"{rec['kernel']} {rec['status']}; {len(rec['files'])} files in {work / 'output'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
