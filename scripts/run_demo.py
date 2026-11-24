"""Start the Parallax demo in one command.

    python scripts/run_demo.py              # make the demo footage if needed, then serve on http://localhost:8000
    python scripts/run_demo.py --port 8010

The demo site uses synthetic cameras that the project generates itself, so it needs no downloads, no keys and no
accounts. Without a local reasoning model the planner that runs is labelled scripted-offline-planner in every case,
and its output is a demonstration, never a result. Press Ctrl+C to stop the server.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def venv_python() -> Path:
    return ROOT / ".venv" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")


def parallax(*args: str) -> int:
    env = dict(os.environ, PYTHONUTF8="1")
    return subprocess.run([str(venv_python()), "-m", "parallax.cli.main", *args], cwd=ROOT, env=env).returncode


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--speed", type=float, default=2.0, help="playback speed of the synthetic cameras")
    args = ap.parse_args()

    if not venv_python().exists():
        print("The virtual environment is missing. Run: python scripts/setup_dev.py")
        return 1
    if not (ROOT / "data" / "demo" / "videos").exists():
        print("Making the synthetic demo footage (about 1.5 minutes, once only) ...")
        if parallax("demo", "footage") != 0:
            print("Making the demo footage failed. See the messages above.")
            return 1
    if not (ROOT / "frontend" / "dist" / "index.html").exists():
        print("Note: the web app is not built, so the browser page will be empty. Run: python scripts/setup_dev.py")
    print("\nStarting the server. The first start takes several minutes because Module 2 is calibrated on the demo footage.")
    print(f"When the server says it is running, open http://localhost:{args.port} in your browser. Press Ctrl+C to stop.\n")
    return parallax("serve", "--site", "configs/sites/demo.yaml", "--speed", str(args.speed), "--port", str(args.port))


if __name__ == "__main__":
    raise SystemExit(main())
