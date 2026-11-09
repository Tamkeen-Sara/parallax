"""Writing rules that apply to every text file in the repository, and the ownership in CLAUDE.md."""

from __future__ import annotations

import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FORBIDDEN = {chr(0x2014): "em dash", chr(0x2013): "en dash"}
TEXT_SUFFIXES = {".py", ".md", ".yaml", ".yml", ".toml", ".json", ".ts", ".tsx", ".css", ".html", ".txt",
                 ".ipynb", ".cfg", ".ini", ".sh", ".ps1", ".mjs", ".js", ".example", ""}
SKIP_PARTS = {".git", ".venv", "node_modules", "data", "runs", "build", "dist", "artifacts", "__pycache__"}


def repo_text_files() -> list[Path]:
    """Tracked and untracked (not ignored) files; falls back to a walk when git is unavailable."""
    try:
        out = subprocess.run(["git", "ls-files", "--cached", "--others", "--exclude-standard"], cwd=ROOT,
                             capture_output=True, text=True, check=True).stdout
        paths = [ROOT / line for line in out.splitlines() if line.strip()]
    except (OSError, subprocess.CalledProcessError):
        paths = [p for p in ROOT.rglob("*") if p.is_file()]
    keep = []
    for p in paths:
        rel = p.relative_to(ROOT)
        if set(rel.parts) & SKIP_PARTS or p.suffix.lower() not in TEXT_SUFFIXES or not p.is_file():
            continue
        if p.name == "package-lock.json":
            continue
        keep.append(p)
    return keep


def test_no_em_or_en_dashes_anywhere():
    hits = []
    for p in repo_text_files():
        try:
            text = p.read_text(encoding="utf-8")
        except (UnicodeDecodeError, OSError):
            continue
        for n, line in enumerate(text.splitlines(), 1):
            for ch, name in FORBIDDEN.items():
                if ch in line:
                    hits.append(f"{p.relative_to(ROOT)}:{n} has an {name}")
    assert not hits, "\n".join(hits[:50])


def _owner_line(text: str, person: str) -> str:
    m = re.search(rf"^- {person}:(.*?)(?=^- |\n\n)", text, re.S | re.M)
    assert m, f"CLAUDE.md does not list an owner line for {person}"
    return " ".join(m.group(1).split()).lower()


def test_claude_md_names_the_plan_owners():
    text = (ROOT / "CLAUDE.md").read_text(encoding="utf-8")
    expected = {
        "Tamkeen Sara": ["module 2", "live pipeline", "orchestrator", "evidence board", "offline evaluation", "coordination"],
        "Sana Khan Khitran": ["module 1", "activity log", "data pipeline", "annotation pipeline", "training pipeline"],
        "Muhammad Furqan Raza": ["module 3", "backend", "web app", "alerts", "evaluation suites", "live system monitoring"],
    }
    for person, duties in expected.items():
        line = _owner_line(text, person)
        missing = [d for d in duties if d not in line]
        assert not missing, f"{person} in CLAUDE.md is missing {missing}"
    assert "training pipeline" not in _owner_line(text, "Muhammad Furqan Raza")
    assert "live pipeline" not in _owner_line(text, "Sana Khan Khitran")


def test_claude_md_states_the_campus_rules():
    text = (ROOT / "CLAUDE.md").read_text(encoding="utf-8").lower()
    for phrase in ("footage folder is read only", "goes to any external service", "lab workstation", "qwen3"):
        assert phrase in text, phrase
