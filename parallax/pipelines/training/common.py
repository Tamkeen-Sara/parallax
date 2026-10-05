"""Small helpers shared by every trainer: the result record and provenance (no torch at import)."""

from __future__ import annotations

import json
import os
import platform as _platform
import subprocess
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Optional


@dataclass
class TrainResult:
    """What a finished training run produced. ``summary.json`` in the output folder holds the same data."""

    run_id: str
    module: str
    component: str
    bundle_path: str
    bundle_dir: str
    version: str
    config_hash: str
    metrics: dict[str, Any] = field(default_factory=dict)
    calibration: dict[str, Any] = field(default_factory=dict)
    training: dict[str, Any] = field(default_factory=dict)
    timings: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def write(self, path: str | Path) -> Path:
        p = Path(path)
        p.write_text(json.dumps(self.to_dict(), indent=2, default=str))
        return p


def git_commit(repo_dir: Optional[str | Path] = None) -> Optional[str]:
    """The commit this code came from.

    Order of preference: the ``PARALLAX_GIT_COMMIT`` environment variable, the commit pip
    recorded when the package was installed from ``git+https://...`` (PEP 610
    ``direct_url.json``), and finally ``git rev-parse HEAD`` in the source tree.
    """
    env = os.environ.get("PARALLAX_GIT_COMMIT")
    if env:
        return env
    try:
        from importlib import metadata

        raw = metadata.distribution("parallax").read_text("direct_url.json")
        if raw:
            info = json.loads(raw)
            commit = info.get("vcs_info", {}).get("commit_id")
            if commit:
                return commit
    except Exception:
        pass
    root = Path(repo_dir) if repo_dir else Path(__file__).resolve().parents[3]
    try:
        out = subprocess.run(["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True, timeout=5)
        if out.returncode == 0:
            return out.stdout.strip()
    except Exception:
        pass
    return None


def platform_info() -> dict[str, Any]:
    """Where the run happened: Kaggle or local, the accelerator, and library versions."""
    info: dict[str, Any] = {
        "platform": "kaggle" if os.environ.get("KAGGLE_KERNEL_RUN_TYPE") else "local",
        "python": _platform.python_version(),
        "host_os": f"{_platform.system()} {_platform.release()}",
    }
    try:
        import torch

        info["torch"] = torch.__version__
        if torch.cuda.is_available():
            n = torch.cuda.device_count()
            info["hardware"] = f"{n}x {torch.cuda.get_device_name(0)}"
        else:
            info["hardware"] = f"cpu ({os.cpu_count()} cores)"
    except ImportError:
        info["hardware"] = f"cpu ({os.cpu_count()} cores)"
    return info
