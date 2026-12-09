"""Make the MEVA site A building model small enough for the 3D site view (Phase A U2).

MEVA publishes a coarse 3D model of its site (``mutc_coarse.ply``, about 83 MB), which is too large for
git and for a browser. This script runs as a Kaggle CPU kernel on public data only. It downloads the
model from the public MEVA bucket and checks that the model shares the frame of the KRTD camera
models: every modelled camera should stand a few metres above the mesh surface below it. It then cuts
the mesh to the area around the cameras, applies the frame rotation the site configuration uses (so
the buildings line up with the GPS truth exactly as the ground paths do), simplifies it and writes a
GLB in the 3D view's frame (x east, y up, z south). A report records every number of the check.

Usage (local, or pushed as a Kaggle script with the KRTD files embedded by ``--embed``)::

    python scripts/meva/site_mesh.py --out <dir>
    python scripts/meva/site_mesh.py --embed configs/meva/site_a/camera_models --write-kernel <file.py>
    python scripts/meva/site_mesh.py --install <site_a_mesh.glb> <site_a_mesh.json> --out data/meva_a
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import urllib.request
from pathlib import Path

BUCKET = "https://mevadata-public-01.s3.amazonaws.com"
MODEL = "mutc-3d-model/mutc_coarse.ply"
README = "mutc-3d-model/README.txt"
FRAME_ROTATION_DEG = 180.0
MARGIN_M = 120.0
TARGET_FACES = 60000

# Filled in by --write-kernel: camera id to the text of its KRTD file.
KRTD: dict[str, str] = {}


def _krtd(text: str):
    import numpy as np

    rows = [line.split() for line in text.splitlines() if line.strip()]
    R = np.array(rows[3:6], float)
    T = np.array(rows[6], float)
    return -R.T @ T


def _fetch(key: str, dst: Path) -> Path:
    if not dst.exists():
        dst.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(f"{BUCKET}/{key}", timeout=600) as r, open(dst, "wb") as fh:
            while chunk := r.read(1 << 20):
                fh.write(chunk)
    return dst


def build(out: Path, krtd: dict[str, str]) -> dict:
    import numpy as np
    import trimesh

    out.mkdir(parents=True, exist_ok=True)
    readme = _fetch(README, out / "README.txt").read_text(encoding="utf-8", errors="replace")
    mesh = trimesh.load(_fetch(MODEL, out / "mutc_coarse.ply"), force="mesh", process=False)
    report: dict = {
        "source": f"{BUCKET}/{MODEL}",
        "licence": "MEVA, Kitware Inc. and IARPA, CC BY 4.0",
        "readme_head": readme[:1500],
        "vertices": int(len(mesh.vertices)),
        "faces": int(len(mesh.faces)),
        "bounds": mesh.bounds.round(2).tolist(),
        "has_vertex_colours": bool(getattr(mesh.visual, "kind", None) == "vertex"),
    }

    # The check: in the models' frame, each camera centre should be a few metres above the mesh
    # surface straight below it. A ray cast down from the centre finds that surface.
    centres = {cid: _krtd(t) for cid, t in sorted(krtd.items())}
    check = {}
    for cid, c in centres.items():
        hits, _, _ = mesh.ray.intersects_location([c + [0, 0, 500.0]], [[0, 0, -1.0]], multiple_hits=True)
        below = sorted(h[2] for h in hits if h[2] <= c[2] + 0.5)
        near = np.linalg.norm(mesh.vertices[:, :2] - c[:2], axis=1) < 15
        check[cid] = {
            "centre": c.round(2).tolist(),
            "surface_below_z": round(float(below[-1]), 2) if below else None,
            "height_above_surface_m": round(float(c[2] - below[-1]), 2) if below else None,
            "vertices_within_15m": int(near.sum()),
        }
    report["camera_check"] = check
    heights = [v["height_above_surface_m"] for v in check.values() if v["height_above_surface_m"] is not None]
    report["frame_agrees"] = bool(heights) and len(heights) >= len(check) - 1 and all(0.5 < h < 40 for h in heights)

    # Cut to the cameras' neighbourhood, simplify, rotate into true east and north, then into the
    # scene frame (x east, y up, z south). Ground is z = 0 in the site configuration.
    xy = np.array([c[:2] for c in centres.values()])
    lo, hi = xy.min(0) - MARGIN_M, xy.max(0) + MARGIN_M
    keep = np.all((mesh.triangles_center[:, :2] >= lo) & (mesh.triangles_center[:, :2] <= hi), axis=1)
    part = mesh.submesh([np.nonzero(keep)[0]], append=True)
    report["faces_in_area"] = int(len(part.faces))
    if len(part.faces) > TARGET_FACES:
        part = part.simplify_quadric_decimation(face_count=TARGET_FACES)
    th = np.radians(FRAME_ROTATION_DEG)
    rot = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
    v = np.asarray(part.vertices, float).copy()
    en = v[:, :2] @ rot.T
    scene = np.column_stack([en[:, 0], v[:, 2], -en[:, 1]])
    glb_mesh = trimesh.Trimesh(vertices=scene, faces=part.faces, process=True)
    glb = out / "site_a_mesh.glb"
    glb_mesh.export(glb)
    report.update(
        faces_out=int(len(glb_mesh.faces)),
        glb_bytes=glb.stat().st_size,
        frame_rotation_deg=FRAME_ROTATION_DEG,
        area_models_frame=[lo.round(1).tolist(), hi.round(1).tolist()],
        scene_frame="x east, y up, z south, metres; same frame as GET /api/spatial/layout",
    )
    (out / "site_a_mesh.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (out / "mutc_coarse.ply").unlink(missing_ok=True)
    return report


def install(glb: Path, report: Path, dest: Path) -> dict:
    """Copy a built GLB and its report into the data folder, where ``spatial.site_mesh`` finds it."""
    import shutil

    dest.mkdir(parents=True, exist_ok=True)
    doc = json.loads(report.read_text(encoding="utf-8"))
    doc.pop("readme_head", None)
    shutil.copyfile(glb, dest / "site_a_mesh.glb")
    (dest / "site_a_mesh.json").write_text(json.dumps(doc, indent=2), encoding="utf-8")
    return {"faces": doc["faces_out"], "glb_bytes": doc["glb_bytes"], "frame_agrees": doc["frame_agrees"]}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default="/kaggle/working")
    ap.add_argument("--embed", help="Folder of KRTD files to embed in a kernel script")
    ap.add_argument("--write-kernel", help="Write this script, with the KRTD files embedded, to this path")
    ap.add_argument("--install", nargs=2, metavar=("GLB", "REPORT"), help="Install a built GLB and its report into --out")
    a = ap.parse_args()
    if a.install:
        print(json.dumps(install(Path(a.install[0]), Path(a.install[1]), Path(a.out))))
        return
    if a.write_kernel:
        files = sorted(Path(a.embed).glob("*.krtd"))
        emb = {f.stem.split(".")[-1]: f.read_text(encoding="utf-8") for f in files}
        src = Path(__file__).read_text(encoding="utf-8").replace("KRTD: dict[str, str] = {}", f"KRTD: dict[str, str] = {emb!r}", 1)
        Path(a.write_kernel).write_text(src, encoding="utf-8")
        return
    if not KRTD:
        sys.exit("no KRTD models embedded; write the kernel with --embed and --write-kernel")
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "trimesh", "fast-simplification", "rtree"], check=False)
    print(json.dumps(build(Path(a.out), KRTD), indent=2))


if __name__ == "__main__":
    main()
