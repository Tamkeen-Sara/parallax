"""Runs the Grounded SAM 2 annotator on a Kaggle GPU, on one PUBLIC clip.

This file is uploaded as a Kaggle script kernel by ``parallax annotate gsam2-kaggle``. It expects two
attached datasets: the parallax code wheel and a dataset holding ``clip.mp4`` and ``run.json``
(``{"prompts": "person.", "data_class": "public", ...}``). It refuses anything that is not marked
public. Outputs go to /kaggle/working: ``<clip_id>.txt`` (MOT rows) and ``report.json``.
"""

import glob
import json
import os
import subprocess
import sys
import time

GSAM2_COMMIT = "b7a9c29f196edff0eb54dbe14588d7ae5e3dde28"  # IDEA-Research/Grounded-SAM-2, checked on 2026-11-10
CKPT_URL = "https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_large.pt"


def sh(*args, **kw):
    print("+", " ".join(args), flush=True)
    subprocess.run(list(args), check=True, **kw)


def main():
    runs = glob.glob("/kaggle/input/**/run.json", recursive=True)
    if not runs:
        sys.exit("no run.json under /kaggle/input; attach the clip dataset")
    run = json.load(open(runs[0]))
    if run.get("data_class") != "public":
        sys.exit("refusing to run: the clip is not marked data_class public")
    clip_path = os.path.join(os.path.dirname(runs[0]), "clip.mp4")
    wheels = sorted(glob.glob("/kaggle/input/**/parallax-*.whl", recursive=True))
    if not wheels:
        sys.exit("no parallax wheel under /kaggle/input; attach the code dataset")
    sh(sys.executable, "-m", "pip", "install", "-q", "--no-deps", wheels[-1])
    sh(sys.executable, "-m", "pip", "install", "-q", "pydantic>=2.6", "typer", "sqlalchemy", "httpx", "python-dotenv", "av", "scipy")
    for b in glob.glob("/kaggle/input/**/BUILD.json", recursive=True)[:1]:
        print(open(b).read())

    t0 = time.time()
    if not os.path.isdir("/tmp/gsam2"):
        sh("git", "clone", "-q", "https://github.com/IDEA-Research/Grounded-SAM-2", "/tmp/gsam2")
    sh("git", "-C", "/tmp/gsam2", "checkout", "-q", GSAM2_COMMIT)
    env = {**os.environ, "SAM2_BUILD_CUDA": "0", "SAM2_BUILD_ALLOW_ERRORS": "1"}
    sh(sys.executable, "-m", "pip", "install", "-q", "-e", "/tmp/gsam2", env=env)
    ckpt = "/tmp/sam2.1_hiera_large.pt"
    if not os.path.isfile(ckpt):
        sh("wget", "-q", "-O", ckpt, CKPT_URL)
    setup_s = time.time() - t0
    # An editable install made after the interpreter started is not on sys.path yet, so add the repository itself.
    import importlib

    sys.path.insert(0, "/tmp/gsam2")
    importlib.invalidate_caches()

    from pathlib import Path

    import cv2
    import torch

    from parallax.pipelines.data.annotate import make_annotator, write_mot

    cap = cv2.VideoCapture(clip_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    frames = []
    while len(frames) < int(run.get("max_frames", 150)):
        ok, img = cap.read()
        if not ok:
            break
        frames.append(img)
    cap.release()

    params = {"prompts": run.get("prompts", "person."), "chunk": int(run.get("chunk", 30)), "device": "cuda",
              "sam2_checkpoint": ckpt, "sam2_config": "configs/sam2.1/sam2.1_hiera_l.yaml"}
    ann = make_annotator("grounded_sam2", params)
    t1 = time.time()
    rows = ann.annotate(iter(frames), fps)
    run_s = time.time() - t1
    write_mot(Path("/kaggle/working/" + run.get("clip_id", "clip") + ".txt"), rows)
    per_frame = {}
    for r in rows:
        per_frame[r.frame] = per_frame.get(r.frame, 0) + 1
    report = {
        "annotator": "grounded_sam2", "params": ann.describe()["params"], "clip": run.get("clip_id"), "data_source": run.get("data_source"),
        "frames": len(frames), "fps": fps, "boxes": len(rows), "tracks": len({r.track_id for r in rows}),
        "mean_boxes_per_frame": round(len(rows) / max(1, len(frames)), 3), "seconds_setup": round(setup_s, 1), "seconds_annotate": round(run_s, 1),
        "annotate_fps": round(len(frames) / run_s, 2) if run_s else None, "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "torch": torch.__version__, "gsam2_commit": GSAM2_COMMIT,
    }
    json.dump(report, open("/kaggle/working/report.json", "w"), indent=2)
    print(json.dumps(report, indent=2))


try:
    main()
except BaseException:
    import traceback

    # Save the traceback beside the outputs so a failed run can be read without the full kernel log.
    open("/kaggle/working/error.txt", "w").write(traceback.format_exc())
    raise
