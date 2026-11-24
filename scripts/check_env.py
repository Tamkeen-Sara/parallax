"""Show what is ready on this machine and what is still missing, in plain words.

    python scripts/check_env.py

It never changes anything and never prints a secret: for the settings file it lists only which keys are filled in.
Each missing item says what it would unlock, so you can decide whether you need it.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATASETS = ["avenue", "chirla", "le2i", "market1501", "rstpreid"]
MODEL_FILES = [
    "models/qwen3-4b/Qwen3-4B-Q4_K_M.gguf",
    "models/qwen3-vl-2b/Qwen3-VL-2B-Instruct-Q8_0.gguf",
    "models/qwen3-vl-2b/mmproj-Qwen3-VL-2B-Instruct-Q8_0.gguf",
]
BUNDLES = ["reid/appearance", "reid/gait", "anomaly/fall", "search/text_image"]
CAMPUS_FILES = ["configs/sites/campus_real.yaml", "configs/timetable/seecs_fall2026.csv", "configs/timetable/seecs_rooms.csv"]
ENV_KEYS = ["HF_TOKEN", "GROQ_API_KEYS", "ANTHROPIC_API_KEY"]


@dataclass
class Check:
    name: str
    ok: bool
    detail: str
    unlocks: str = ""
    essential: bool = False


def venv_python(root: Path) -> Path:
    return root / ".venv" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")


def env_keys_filled(env_path: Path) -> dict[str, bool]:
    """Which keys of the settings file have a value. The values themselves are never read out."""
    filled = {k: False for k in ENV_KEYS}
    if not env_path.exists():
        return filled
    for line in env_path.read_text(encoding="utf-8", errors="replace").splitlines():
        if "=" in line and not line.lstrip().startswith("#"):
            key, _, value = line.partition("=")
            if key.strip() in filled and value.strip():
                filled[key.strip()] = True
    return filled


def production_bundles(root: Path) -> list[str]:
    reg = root / "artifacts" / "registry.json"
    if not reg.exists():
        return []
    try:
        entries = json.loads(reg.read_text(encoding="utf-8")).get("entries", {})
    except (OSError, ValueError):
        return []
    return sorted(k for k, v in entries.items() if v.get("production"))


def gather(root: Path = ROOT) -> list[Check]:
    checks: list[Check] = []
    py_ok = sys.version_info >= (3, 11)
    checks.append(Check("Python 3.11 or newer", py_ok, sys.version.split()[0], "everything", essential=True))
    vpy = venv_python(root)
    checks.append(Check("Virtual environment (.venv)", vpy.exists(), "found" if vpy.exists() else "missing", "everything; run scripts/setup_dev.py", essential=True))
    importable = False
    if vpy.exists():
        importable = subprocess.run([str(vpy), "-c", "import parallax"], capture_output=True, cwd=root).returncode == 0
    checks.append(Check("Parallax installed in .venv", importable, "yes" if importable else "no", "everything; run scripts/setup_dev.py", essential=True))
    node = shutil.which("node")
    checks.append(Check("Node.js", bool(node), "found" if node else "missing", "building the web app"))
    built = (root / "frontend" / "dist" / "index.html").exists()
    checks.append(Check("Web app built (frontend/dist)", built, "yes" if built else "no", "the browser interface; run scripts/setup_dev.py"))
    env_path = root / ".env"
    checks.append(Check("Settings file (.env)", env_path.exists(), "found" if env_path.exists() else "missing", "optional keys; copy .env.example"))
    filled = env_keys_filled(env_path)
    for key, desc in (("HF_TOKEN", "downloading the CHIRLA dataset"), ("GROQ_API_KEYS", "the optional hosted agent experiment on public data"), ("ANTHROPIC_API_KEY", "the optional hosted agent experiment on public data")):
        checks.append(Check(f"  {key}", filled[key], "set" if filled[key] else "empty", desc))
    kaggle = (Path.home() / ".kaggle" / "access_token").exists() or (Path.home() / ".kaggle" / "kaggle.json").exists()
    checks.append(Check("Kaggle token (~/.kaggle)", kaggle, "found" if kaggle else "missing", "training on Kaggle and downloading Kaggle datasets"))
    docker = bool(shutil.which("docker"))
    checks.append(Check("Docker", docker, "found" if docker else "missing", "the local AI model servers and CVAT"))
    have = [d for d in DATASETS if (root / "data" / d).exists()]
    checks.append(Check("Public datasets (data/)", bool(have), ", ".join(have) if have else "none", "training and the public data site; tests and the demo need none"))
    demo = (root / "data" / "demo" / "videos").exists()
    checks.append(Check("Demo footage (data/demo)", demo, "yes" if demo else "no", "the demo site; run scripts/run_demo.py"))
    present = [m for m in MODEL_FILES if (root / m).exists()]
    checks.append(Check("Local AI models (models/)", len(present) == len(MODEL_FILES), f"{len(present)} of {len(MODEL_FILES)} files", "the local reasoning agent and vision model; run scripts/fetch_models.py"))
    prod = production_bundles(root)
    missing = [b for b in BUNDLES if b not in prod]
    checks.append(Check("Trained model bundles (artifacts/)", not missing, f"{len(BUNDLES) - len(missing)} of {len(BUNDLES)} in production", "real models instead of stand-ins; ask Tamkeen for the bundle pack"))
    campus = [c for c in CAMPUS_FILES if (root / c).exists()]
    checks.append(Check("Campus site files", len(campus) == len(CAMPUS_FILES), f"{len(campus)} of {len(CAMPUS_FILES)}", "the real campus site; ask Tamkeen for the private pack"))
    return checks


def summarise(checks: list[Check]) -> list[str]:
    ok = {c.name: c.ok for c in checks}
    lines = []
    core = ok["Python 3.11 or newer"] and ok["Virtual environment (.venv)"] and ok["Parallax installed in .venv"]
    lines.append(("Run the tests and the demo", core))
    lines.append(("Use the web app in the browser", core and ok["Web app built (frontend/dist)"]))
    lines.append(("Use the real trained models", core and ok["Trained model bundles (artifacts/)"]))
    lines.append(("Run the local AI agent and vision model", ok["Docker"] and ok["Local AI models (models/)"]))
    lines.append(("Open the real campus site", core and ok["Campus site files"] and ok["Trained model bundles (artifacts/)"]))
    return [f"  {'yes' if v else 'no '}  {k}" for k, v in lines]


def main() -> int:
    checks = gather()
    width = max(len(c.name) for c in checks)
    print(f"Parallax environment check for {ROOT}\n")
    for c in checks:
        flag = "ok     " if c.ok else ("MISSING" if c.essential else "missing")
        extra = "" if c.ok or not c.unlocks else f"   needed for: {c.unlocks}"
        print(f"  {flag}  {c.name.ljust(width)}  {c.detail}{extra}")
    print("\nWhat you can do right now:")
    print("\n".join(summarise(checks)))
    return 0 if all(c.ok for c in checks if c.essential) else 1


if __name__ == "__main__":
    raise SystemExit(main())
