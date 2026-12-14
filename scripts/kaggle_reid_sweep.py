"""Replay Module 2 on a public site's perception cache with several settings at once, on a Kaggle GPU.

A replay of the CHIRLA cache on the laptop takes about three hours, nearly all of it in the gait
model, which runs on the CPU for every walking sequence. On Kaggle the first variant runs alone on
the GPU and records every gait vector in a memo; the other variants then run three at a time and
read the memo, so the gait model is not run again. Each variant is the same ``reid_lab.py run`` as
on the laptop (calibration on the first day only, then every day scored against the site's
identity truth) and writes one JSON file.

The cache, the appearance bundle's calibration and the site file are public data (CHIRLA and CUHK
Avenue). A campus site is refused.

    python scripts/kaggle_reid_sweep.py --cache runs/perception_cache/trained/campus_cache.pkl --site configs/sites/campus.yaml \
        --variant base= --variant cost8=reid.calibration_wrong_cost=8
"""

from __future__ import annotations

import argparse
import json
import pickle
import shutil
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.kaggle_perception_cache import INSTALL  # noqa: E402

RUN = r'''import glob, json, os, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

repo = Path("/kaggle/working/repo")
work = Path("/kaggle/working")
cache = next(iter(glob.glob(f"/kaggle/input/**/{CACHE_NAME}", recursive=True)))
gait = None
for m in glob.glob(f"/kaggle/input/**/{BUNDLES_NAME}/**/manifest.json", recursive=True):
    man = json.loads(Path(m).read_text())
    if man.get("module") == "reid" and man.get("component") == "gait":
        gait = str(Path(m).parent)
assert gait, "no reid/gait bundle in the bundles dataset"
memo = str(work / "gait_memo.npz")

def one(name, sets, record=False):
    args = [sys.executable, str(repo / "scripts/module2/reid_lab.py"), "run", "--cache", cache, "--site", str(repo / "site.yaml"),
            "--gait", gait, "--embedder-calibration", str(repo / "embedder_calibration.json"),
            "--set", f"reid.gait_memo={memo}", "--set", f"reid.gait_memo_record={'true' if record else 'false'}"]
    for s in sets:
        args += ["--set", s]
    t0 = time.time()
    p = subprocess.run(args, capture_output=True, text=True, cwd=str(repo))
    (work / f"{name}.log").write_text(p.stdout[-20000:] + "\n" + p.stderr[-20000:])
    line = next((l for l in reversed(p.stdout.splitlines()) if l.startswith("{")), None)
    if p.returncode != 0 or line is None:
        print(name, "failed", p.returncode, p.stderr[-1500:], flush=True)
        return name, None
    out = json.loads(line)
    out["variant"], out["seconds"] = name, round(time.time() - t0)
    (work / f"{name}.json").write_text(json.dumps(out, indent=1))
    print(name, round(time.time() - t0), "s", json.dumps(out["metrics"]), flush=True)
    return name, out

names = list(VARIANTS)
first = names[0]
one(first, VARIANTS[first], record=True)
print("gait memo", os.path.getsize(memo) if os.path.exists(memo) else "missing", flush=True)
with ThreadPoolExecutor(3) as pool:
    results = list(pool.map(lambda n: one(n, VARIANTS[n]), names[1:]))
summary = {n: (json.loads((work / f"{n}.json").read_text())["metrics"] if (work / f"{n}.json").exists() else None) for n in names}
(work / "sweep_summary.json").write_text(json.dumps({"variants": VARIANTS, "metrics": summary}, indent=1))
print(json.dumps(summary, indent=1))'''


def notebook(scripts: dict[str, str], variants: dict[str, list[str]], cache_name: str, bundles: str) -> dict:
    def cell(src: str) -> dict:
        return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": src.splitlines(keepends=True)}

    params = (f"SCRIPTS = {json.dumps(scripts)}\nVARIANTS = {json.dumps(variants)}\nCACHE_NAME = {json.dumps(cache_name)}\n"
              f"BUNDLES_NAME = {json.dumps(bundles.split('/')[-1])}\n"
              "from pathlib import Path\n"
              "for rel, text in SCRIPTS.items():\n"
              "    p = Path('/kaggle/working/repo') / rel\n"
              "    p.parent.mkdir(parents=True, exist_ok=True)\n"
              "    p.write_text(text)")
    return {"cells": [cell(INSTALL.replace("__EXTRA_PIP__", "[]")), cell(params), cell(RUN)],
            "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "language_info": {"name": "python"}},
            "nbformat": 4, "nbformat_minor": 5}


def parse_variants(items: list[str]) -> dict[str, list[str]]:
    """``name=key=value,key=value`` into {name: ["key=value", ...]}; ``name=`` is the unchanged site."""
    out: dict[str, list[str]] = {}
    for it in items:
        name, _, rest = it.partition("=")
        if not name or name in out:
            raise SystemExit(f"each variant needs a new name: {it!r}")
        out[name] = [s for s in rest.split(",") if s]
    return out


def main(argv: list[str] | None = None) -> int:
    from parallax.pipelines.training import kaggle as kg
    from parallax.pipelines.training import kaggle_runner as kr

    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--cache", required=True)
    ap.add_argument("--site", required=True)
    ap.add_argument("--variant", action="append", default=[], help="name=reid.key=value,reid.key2=value; the first is run alone and records the gait memo")
    ap.add_argument("--dataset", default="tamkeensara/parallax-reid-lab-cache")
    ap.add_argument("--bundles", default="tamkeensara/parallax-bundles-public")
    ap.add_argument("--slug", default="tamkeensara/reid-sweep-chirla")
    ap.add_argument("--no-upload", action="store_true", help="the cache dataset on Kaggle is already current")
    a = ap.parse_args(argv)

    raw = yaml.safe_load(Path(a.site).read_text(encoding="utf-8"))
    if raw.get("data_class", "campus") != "public":
        raise SystemExit("refusing: the sweep runs on Kaggle, so the site must be data_class: public")
    with open(a.cache, "rb") as fh:
        meta = pickle.load(fh)["meta"]
    if meta.get("site") and meta["site"] != (raw.get("site_id") or raw.get("site")):
        raise SystemExit(f"the cache was built for site {meta['site']}, not this site file")
    from parallax.core.bundle import Registry

    bdir = Registry(raw.get("store", {}).get("artifacts_dir", "artifacts")).resolve("reid", "appearance", meta.get("appearance"))
    if bdir is None or not (Path(bdir) / "calibration.json").exists():
        raise SystemExit(f"appearance bundle {meta.get('appearance')} and its calibration are not in the local registry")
    variants = parse_variants(a.variant or ["base="])
    scripts = {"scripts/module2/reid_lab.py": (ROOT / "scripts/module2/reid_lab.py").read_text(encoding="utf-8"),
               "configs/suites/mtmc_demo.yaml": (ROOT / "configs/suites/mtmc_demo.yaml").read_text(encoding="utf-8"),
               "site.yaml": yaml.safe_dump(raw, sort_keys=False),
               "embedder_calibration.json": (Path(bdir) / "calibration.json").read_text(encoding="utf-8")}

    name = a.slug.split("/")[-1]
    work = Path("runs/kaggle") / name
    stage = work / "dataset"
    if stage.exists():
        shutil.rmtree(stage)
    stage.mkdir(parents=True)
    shutil.copy(a.cache, stage / Path(a.cache).name)
    (stage / "dataset-metadata.json").write_text(json.dumps({"title": a.dataset.split("/")[1], "id": a.dataset, "licenses": [{"name": "other"}]}, indent=2))
    cli = kg.KaggleCLI()
    try:
        if a.no_upload:
            cli.run("datasets", "status", a.dataset)
            raise LookupError
        cli.run("datasets", "status", a.dataset)
        print(cli.run("datasets", "version", "-p", str(stage), "-m", f"cache {Path(a.cache).name}").strip(), flush=True)
    except LookupError:
        print("cache dataset already on Kaggle; not uploaded again", flush=True)
    except kg.KaggleError:
        print(cli.run("datasets", "create", "-p", str(stage)).strip(), flush=True)
    nb_path = work / f"{name}.ipynb"
    nb_path.write_text(json.dumps(notebook(scripts, variants, Path(a.cache).name, a.bundles), indent=1), encoding="utf-8")
    print(f"notebook {nb_path}; variants {list(variants)}", flush=True)
    rec = kr.run_notebook(nb_path, datasets=[a.dataset, a.bundles], gpu=True, internet=True, out=work, slug=a.slug,
                          file_pattern=r"\.json$|\.log$", on_status=lambda st, t: print(f"[{t / 60:6.1f} min] {st}", flush=True))
    print(f"{rec['kernel']} {rec['status']}; {len(rec['files'])} files in {work / 'output'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
