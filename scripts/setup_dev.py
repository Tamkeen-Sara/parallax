"""One command to set up Parallax after cloning the repository.

    python scripts/setup_dev.py                 # full setup, about 5 to 10 minutes
    python scripts/setup_dev.py --skip-frontend # no Node.js needed (the web app will not be built)
    python scripts/setup_dev.py --extras perception,train   # on a GPU machine

It uses only the Python standard library, so any Python 3.11 or newer can run it. Each step prints ok or FAILED, and
the first failure stops the script with the last lines of the command output, so nothing fails silently.
Run `python scripts/check_env.py` at any time to see what is ready and what is still missing.
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MIN_PYTHON = (3, 11)
MIN_NODE = 18
SMOKE_TESTS = ["tests/test_timetable.py", "tests/test_sampling.py", "tests/test_timetable_import.py", "tests/test_cvat_labels.py"]


class SetupError(RuntimeError):
    pass


def venv_python() -> Path:
    return ROOT / ".venv" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")


def run(cmd: list[str], cwd: Path = ROOT, label: str = "") -> None:
    """Run a command, stream nothing, and raise with the tail of its output if it fails."""
    proc = subprocess.run(cmd, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace")
    if proc.returncode != 0:
        tail = "\n".join(proc.stdout.strip().splitlines()[-25:])
        raise SetupError(f"{label or ' '.join(cmd[:3])} exited with code {proc.returncode}\n{tail}")


def step(name: str):
    def deco(fn):
        def wrapper(*a, **kw):
            print(f"  {name} ...", end=" ", flush=True)
            try:
                result = fn(*a, **kw)
            except SetupError as e:
                print("FAILED")
                print(f"\n{e}\n")
                raise SystemExit(1) from e
            print(result or "ok")
            return result

        return wrapper

    return deco


@step("Python version")
def check_python() -> str:
    if sys.version_info < MIN_PYTHON:
        raise SetupError(f"Python {MIN_PYTHON[0]}.{MIN_PYTHON[1]} or newer is required, found {sys.version.split()[0]}. Install it from python.org and run this script again.")
    return f"ok ({sys.version.split()[0]})"


@step("Git")
def check_git() -> str:
    if not shutil.which("git"):
        raise SetupError("Git was not found. Install Git and run this script again.")
    return "ok"


@step("Node.js")
def check_node(required: bool) -> str:
    node = shutil.which("node")
    if not node:
        if required:
            raise SetupError("Node.js 18 or newer was not found. Install Node 22 from nodejs.org, or run with --skip-frontend if you do not need the web app.")
        return "skipped"
    out = subprocess.run([node, "--version"], capture_output=True, text=True).stdout.strip().lstrip("v")
    major = int(out.split(".")[0]) if out and out.split(".")[0].isdigit() else 0
    if required and major < MIN_NODE:
        raise SetupError(f"Node {out} is too old, version {MIN_NODE} or newer is needed.")
    return f"ok ({out})"


@step("Virtual environment (.venv)")
def make_venv() -> str:
    if venv_python().exists():
        return "already there"
    broken = (ROOT / ".venv").exists()
    # A folder without its Python is a broken environment (for example a half deleted one), so it is rebuilt from scratch.
    run([sys.executable, "-m", "venv", "--clear", str(ROOT / ".venv")], label="creating the virtual environment")
    if not venv_python().exists():
        raise SetupError(f"the virtual environment was created but {venv_python()} is missing. Delete the .venv folder and run this script again.")
    return "rebuilt (the old one was broken)" if broken else "created"


@step("Python packages (the slow step, a few minutes)")
def install_packages(extras: str) -> str:
    py = str(venv_python())
    run([py, "-m", "pip", "install", "--upgrade", "pip", "--quiet"], label="upgrading pip")
    run([py, "-m", "pip", "install", "-e", f".[{extras}]", "--quiet"], label="installing the packages")
    return f"ok (extras: {extras})"


@step("Settings file (.env)")
def make_env() -> str:
    env, example = ROOT / ".env", ROOT / ".env.example"
    if env.exists():
        return "already there"
    if not example.exists():
        raise SetupError(".env.example is missing from the repository.")
    shutil.copy(example, env)
    return "created from .env.example (keys stay empty, they are optional)"


@step("Working folders")
def make_folders() -> str:
    for d in ("data", "runs", "artifacts", "models"):
        (ROOT / d).mkdir(exist_ok=True)
    return "ok"


@step("Web app (npm install and build, a few minutes)")
def build_frontend() -> str:
    npm = shutil.which("npm")
    if not npm:
        raise SetupError("npm was not found next to Node.js.")
    front = ROOT / "frontend"
    run([npm, "install", "--no-audit", "--no-fund"], cwd=front, label="npm install")
    run([npm, "run", "build"], cwd=front, label="npm run build")
    return "ok"


@step("Quick self test")
def smoke_test() -> str:
    py = str(venv_python())
    run([py, "-m", "parallax.cli.main", "--help"], label="parallax --help")
    tests = [t for t in SMOKE_TESTS if (ROOT / t).exists()]
    run([py, "-m", "pytest", "-q", "-p", "no:cacheprovider", *tests], label="the quick tests")
    return f"ok ({len(tests)} test files passed)"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--skip-frontend", action="store_true", help="do not install Node packages or build the web app")
    ap.add_argument("--skip-tests", action="store_true", help="do not run the quick self test at the end")
    ap.add_argument("--extras", default="serve,dev", help="pip extras to install, comma separated (default serve,dev)")
    args = ap.parse_args()

    print(f"Setting up Parallax in {ROOT}\n")
    check_python()
    check_git()
    check_node(required=not args.skip_frontend)
    make_venv()
    install_packages(args.extras)
    make_env()
    make_folders()
    if not args.skip_frontend:
        build_frontend()
    if not args.skip_tests:
        smoke_test()

    activate = r".venv\Scripts\activate" if os.name == "nt" else "source .venv/bin/activate"
    print(
        "\nSetup finished. Next steps:\n"
        f"  1. Activate the environment:   {activate}\n"
        "  2. See what is ready:          python scripts/check_env.py\n"
        "  3. Run the demo:               python scripts/run_demo.py\n"
        "  4. Download local AI models:   python scripts/fetch_models.py   (optional, about 5 GB)\n"
        "The full guide is docs/SETUP.md."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
