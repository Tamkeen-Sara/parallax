"""Replay a public site on a Kaggle GPU to calibrate Module 2 and fill the gait memo.

The laptop has no GPU, and SkeletonGait takes about four seconds per sequence on its CPU, so a
replay of MEVA site A there would take days. This run does the Module 2 work on a Kaggle GPU from
the same perception cache and display proxies the laptop uses (the outputs of the per day cache
runs, attached as inputs): it merges the day caches, calibrates Module 2 on the first recording day
and then replays every recording, recording each gait vector in a memo (``GaitMemo``). The laptop
then replays the site with ``reid.gait_memo`` pointing at the downloaded memo and
``reid.site_calibration`` at the downloaded calibration, and the gait model runs only for a
sequence the memo does not hold.

The gait bundle travels in a private Kaggle dataset (``--bundles``), uploaded from the local
registry. Public data only: a campus site is refused.

With ``--agent-model`` (Phase A C10) the run also serves that Qwen3 model with vLLM on the kernel's
two GPUs, in its own virtual environment so its torch does not replace the one Parallax uses, and the
cascade's uncertain cases go to it as the site's local reasoning model. The run then scores
``configs/suites/orchestrator_soundness.yaml`` on the cases and writes every case to ``cases.jsonl``.

    python scripts/kaggle_site_replay.py --site configs/sites/meva_a.yaml \
        --kernels tamkeensara/perception-cache-meva-a-2018-03-07 tamkeensara/perception-cache-meva-a-2018-03-11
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

from scripts.kaggle_perception_cache import INSTALL  # noqa: E402

RUN = r'''import glob, json, os, time
from pathlib import Path
import yaml
from parallax.core.bundle import Registry
from parallax.core.config import load_settings
from parallax.core.context import Context
from parallax.demo.run import calibrate_site
from parallax.live.runtime import Runtime
from parallax.perception.cache import merge_caches

work, tmp = Path("/kaggle/working"), Path("/kaggle/tmp")
tmp.mkdir(parents=True, exist_ok=True)
os.chdir(tmp)  # calibrate_site writes its scratch store under runs/ in the working folder
caches = sorted(glob.glob(f"/kaggle/input/**/{SITE_NAME}_*_cache.pkl", recursive=True))
assert caches, "no day caches among the attached run outputs"
merged = caches[0]
if len(caches) > 1:
    merged = str(tmp / f"{SITE_NAME}_cache.pkl")
    merge_caches(caches, merged)
print("caches", caches, "->", merged, flush=True)
# A display copy is an mp4 from a cache run, or the original video of a small site uploaded as it is.
proxies = {Path(p).name: p for p in glob.glob("/kaggle/input/**/proxy/*", recursive=True) if Path(p).suffix.lower() in (".mp4", ".avi")}
site = yaml.safe_load(SITE_YAML)
missing = [c["source"] for c in site["cameras"] if Path(c["source"]).name not in proxies]
assert not missing, f"{len(missing)} proxies are not among the attached outputs, for example {missing[:2]}"
for cam in site["cameras"]:
    cam["source"] = proxies[Path(cam["source"]).name]
reg = Registry(tmp / "artifacts")
imports = {}
for component in ("gait", "appearance"):
    found = [p for p in glob.glob("/kaggle/input/**/manifest.json", recursive=True)
             if json.loads(Path(p).read_text()).get("module") == "reid" and json.loads(Path(p).read_text()).get("component") == component]
    assert found, f"no reid/{component} bundle in the attached bundles dataset"
    imports[component] = reg.import_bundle(Path(found[0]).parent)
    reg.promote("reid", component, imports[component]["version"])
imp = imports["gait"]
site["perception"]["cache"] = merged
site["store"] = {"url": f"sqlite:///{tmp}/p.db", "evidence_dir": str(tmp / "evidence"), "eventlog_path": str(tmp / "log.jsonl"),
                 "artifacts_dir": str(tmp / "artifacts")}
site["strict_models"] = False
server = None
if AGENT_MODEL:
    # vLLM in its own virtual environment, so its torch never replaces the one the perception uses.
    # Kaggle's Python 3.13 has no venv module and vLLM has no 3.13 build, so uv makes a Python 3.12
    # environment. T4 GPUs predate vLLM's V1 engine, so the V0 engine runs in fp16 across both GPUs.
    import subprocess, sys, urllib.request
    venv = "/kaggle/tmp/vllm"
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "uv"], check=True)
    subprocess.run([sys.executable, "-m", "uv", "venv", "--python", "3.12", venv], check=True)
    subprocess.run([sys.executable, "-m", "uv", "pip", "install", "--python", f"{venv}/bin/python", VLLM_PIN,
                    # vLLM 0.8.5 reads tokenizer attributes that transformers 5 removed, so its own era is pinned.
                    "transformers==4.51.3"], check=True)
    vlog = open(work / "vllm.log", "w")
    server = subprocess.Popen(
        [f"{venv}/bin/python", "-m", "vllm.entrypoints.openai.api_server", "--model", AGENT_MODEL, "--dtype", "half",
         "--tensor-parallel-size", "2", "--max-model-len", "16384", "--gpu-memory-utilization", "0.80",
         "--enable-auto-tool-choice", "--tool-call-parser", "hermes",
         # vLLM 0.8.5 has no qwen3 parser; deepseek_r1 reads the same <think> tags and needs --enable-reasoning.
         "--enable-reasoning", "--reasoning-parser", "deepseek_r1", "--port", "8001"],
        stdout=vlog, stderr=subprocess.STDOUT, env=dict(os.environ, VLLM_USE_V1="0"))
    t_v = time.time()
    while True:
        try:
            urllib.request.urlopen("http://127.0.0.1:8001/v1/models", timeout=5)
            break
        except Exception:
            assert server.poll() is None, "vLLM exited while starting; see vllm.log in the output"
            assert time.time() - t_v < 2400, "vLLM did not start within 40 minutes; see vllm.log"
            time.sleep(15)
    print("vLLM serving", AGENT_MODEL, "after", round(time.time() - t_v), "s", flush=True)
    site["agent"] = {**site.get("agent", {}), "provider": "openai_compatible", "model": AGENT_MODEL, "base_url": "http://127.0.0.1:8001/v1",
                     "fallback_provider": None, "llm_timeout_s": 300, "max_seconds": 900}
else:
    # Without a model server the cascade's agent is the scripted planner, whose cases are labelled as such.
    site.setdefault("agent", {})["provider"] = "scripted"
# A memo from an earlier run of this site, attached as input, is the starting point.
seed = sorted(glob.glob("/kaggle/input/**/gait_memo.npz", recursive=True))
if seed:
    import shutil
    shutil.copy(seed[0], work / "gait_memo.npz")
    print("gait memo seeded from", seed[0], flush=True)
site.setdefault("reid", {}).update({"gait_memo": str(work / "gait_memo.npz"), "gait_memo_record": True,
                                    "site_calibration": str(work / CALIBRATION_NAME) if CALIBRATION_NAME else None})
site_file = tmp / "site.yaml"
site_file.write_text(yaml.safe_dump(site, sort_keys=False))

t0 = time.time()
shipped = sorted(glob.glob(f"/kaggle/input/**/{CALIBRATION_NAME}", recursive=True)) if CALIBRATION_NAME else []
if shipped:
    # The site's own calibration came with the inputs, so the run uses it as the laptop does instead of calibrating again.
    import shutil
    shutil.copy(shipped[0], work / CALIBRATION_NAME)
    print("site calibration shipped with the inputs:", shipped[0], flush=True)
elif CALIBRATION_NAME:
    cal = calibrate_site(str(site_file))
    print("calibration", {k: cal[k] for k in ("tau_accept", "tau_reject", "margin_ambiguous", "tracklets", "calibrated_on", "gait") if k in cal},
          "in", round(time.time() - t0), "s", flush=True)
else:
    print("no site calibration: the site has no identity truth to calibrate on; the appearance bundle's calibration is used", flush=True)

settings = load_settings(str(site_file))
settings.live.realtime = False
ctx = Context.from_settings(settings)
rt = Runtime(ctx)
used = rt.reid.gait.sess.get_providers()
print("gait session providers", used, flush=True)
assert "CUDAExecutionProvider" in used, "onnxruntime cannot use the GPU; the gait model would take days on the CPU"
t1 = time.time()
rt.run()
stop = [r for r in ctx.log.records(kind="live_stop")][-1]["payload"]
summary = {"site": SITE_NAME, "caches": caches, "recordings": len(settings.cameras), "frames": stop["frames"], "gait_memo": stop["gait_memo"],
           "tracklets": len(ctx.store.query("tracklet", limit=10_000_000)), "calibration": CALIBRATION_NAME or None, "appearance_bundle": imports["appearance"]["version"],
           "calibration_s": round(t1 - t0), "replay_s": round(time.time() - t1), "gait_bundle": imp["version"]}
if AGENT_MODEL:
    from parallax.pipelines.evaluation.evaluators import orchestrator_soundness
    cases = ctx.store.query("case", limit=10_000_000)
    with open(work / "cases.jsonl", "w") as fh:
        for c in cases:
            fh.write(json.dumps(c, default=str) + "\n")
    try:
        ev = orchestrator_soundness(ctx, yaml.safe_load(SUITE_YAML), None)
    except Exception as e:  # a run with no closed case still keeps its log and summary
        ev = {"error": f"{type(e).__name__}: {e}"}
    (work / "orchestrator_soundness.json").write_text(json.dumps(ev, indent=2, default=str))
    summary["agent"] = {"model": AGENT_MODEL, "cases": len(cases), "suite": ev}
    import shutil
    shutil.copy(tmp / "log.jsonl", work / "eventlog.jsonl")
    server.terminate()
(work / "replay_summary.json").write_text(json.dumps(summary, indent=2, default=str))
print(json.dumps(summary, indent=2, default=str))'''


VLLM_PIN = "vllm==0.8.5"


def notebook(site_yaml: str, site_name: str, calibration_name: str, agent_model: str = "", suite_yaml: str = "") -> dict:
    def cell(src: str) -> dict:
        return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": src.splitlines(keepends=True)}

    params = (
        f"SITE_YAML = r'''\n{site_yaml}\n'''\nSITE_NAME = {json.dumps(site_name)}\nCALIBRATION_NAME = {json.dumps(calibration_name)}\n"
        f"AGENT_MODEL = {json.dumps(agent_model)}\nVLLM_PIN = {json.dumps(VLLM_PIN)}\nSUITE_YAML = r'''\n{suite_yaml}\n'''"
    )
    return {
        "cells": [cell(INSTALL.replace("__EXTRA_PIP__", "[]")), cell(params), cell(RUN)],
        "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "language_info": {"name": "python"}},
        "nbformat": 4,
        "nbformat_minor": 5,
    }


def stage_bundles(dataset: str, registry_root: Path, stage: Path) -> Path:
    """Write the production gait bundle as a zip into a dataset folder (Kaggle unpacks it)."""
    from parallax.core.bundle import Registry

    reg = Registry(registry_root)
    if stage.exists():
        shutil.rmtree(stage)
    stage.mkdir(parents=True)
    # The appearance bundle travels too: its calibration sets the thresholds of a site without its own.
    for module, component in (("reid", "gait"), ("reid", "appearance")):
        bundle = reg.resolve(module, component)
        if bundle is None:
            raise SystemExit(f"no {module}/{component} bundle is in production in the local registry")
        shutil.make_archive(str(stage / f"{module}_{component}_{bundle.name}"), "zip", bundle)
    (stage / "dataset-metadata.json").write_text(json.dumps({"title": dataset.split("/")[1], "id": dataset, "licenses": [{"name": "other"}]}, indent=2))
    return stage


def main(argv: list[str] | None = None) -> int:
    from parallax.pipelines.training import kaggle as kg
    from parallax.pipelines.training import kaggle_runner as kr

    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--site", default="configs/sites/meva_a.yaml")
    ap.add_argument("--kernels", nargs="*", default=[], help="the per day perception cache runs, owner/kernel, and optionally an earlier replay whose gait memo seeds this one")
    ap.add_argument("--datasets", nargs="*", default=[], help="datasets that carry the cache, the display videos under proxy/ and optionally the site calibration, instead of cache runs")
    ap.add_argument("--bundles", default="tamkeensara/parallax-bundles-public", help="private dataset that carries the gait bundle")
    ap.add_argument("--no-upload", action="store_true", help="the bundles dataset is already current")
    ap.add_argument("--slug", default="")
    ap.add_argument("--code", default="")
    ap.add_argument("--out-dir", default="")
    ap.add_argument("--no-wait", action="store_true")
    ap.add_argument("--agent-model", default="", help="serve this Qwen3 model with vLLM in the run and send the cascade's cases to it (C10), for example Qwen/Qwen3-8B")
    args = ap.parse_args(argv)
    if not args.kernels and not args.datasets:
        ap.error("give --kernels or --datasets: the run needs a perception cache")
    # The Kaggle CLI prints progress bars that a Windows console code page cannot encode.
    sys.stdout.reconfigure(errors="replace")  # type: ignore[union-attr]

    site_yaml = Path(args.site).read_text(encoding="utf-8")
    site = yaml.safe_load(site_yaml)
    if site.get("data_class", "campus") != "public":
        raise SystemExit("refusing: this run goes to Kaggle, so the site must be data_class: public")
    name = site.get("site_id") or site.get("site")
    if "site_id" in site:
        site["site"] = site.pop("site_id")
    # A site without identity truth (MEVA site A) names no calibration file and is replayed without one.
    cal = site.get("reid", {}).get("site_calibration")
    calibration_name = Path(cal).name if cal else ""
    ap_name = args.slug.split("/")[-1] if args.slug else f"site-replay-{name}"
    run_name = kr.kernel_name(ap_name)
    work = Path(args.out_dir or Path("runs/kaggle") / run_name)
    work.mkdir(parents=True, exist_ok=True)
    nb_path = work / f"{run_name}.ipynb"
    suite_yaml = (ROOT / "configs" / "suites" / "orchestrator_soundness.yaml").read_text(encoding="utf-8") if args.agent_model else ""
    nb_path.write_text(json.dumps(notebook(yaml.safe_dump(site, sort_keys=False), name, calibration_name, args.agent_model, suite_yaml), indent=1))
    if not args.no_upload:
        stage = stage_bundles(args.bundles, ROOT / "artifacts", Path("runs/kaggle") / args.bundles.replace("/", "__") / "data")
        cli = kg.KaggleCLI()
        try:
            cli.run("datasets", "status", args.bundles)
            print(cli.run("datasets", "version", "-p", str(stage), "-m", "gait bundle", "--dir-mode", "zip").strip())
        except kg.KaggleError:
            print(cli.run("datasets", "create", "-p", str(stage), "--dir-mode", "zip").strip())
    print(f"notebook {nb_path}; bundles {args.bundles}; kernels {args.kernels}")
    if args.no_wait:
        return 0
    rec = kr.run_notebook(nb_path, datasets=[args.bundles, *args.datasets], gpu=True, kernel_sources=args.kernels,
                          file_pattern=r"gait_memo\.npz$|\.json$|\.jsonl$|\.log$", internet=True, out=work, slug=args.slug or None,
                          code_dataset=args.code or None, on_status=lambda st, t: print(f"[{t / 60:6.1f} min] {st}", flush=True),
                          # vLLM needs the two T4s: a P100 is too old for it and has one GPU, so an agent run never fails over.
                          **({"queue_failover_s": 0.0} if args.agent_model else {}))
    print(f"{rec['kernel']} {rec['status']}; {len(rec['files'])} files in {work / 'output'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
