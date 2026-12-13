"""Every results table with the run id behind it (task A1 of Phase A).

``configs/results.yaml`` lists each file of ``results/`` with either the command that produces it or
the recorded run that did. :func:`refresh_tables` goes through the tables of one site: a table with a
command is produced again and stamped with the id of the current evaluation run, and a table from a
run this machine cannot repeat keeps the id of its own run. Both write ``run_id`` and ``code_commit``
into the file, and the "Run id of every table" section of ``results/README.md`` lists them all.

A command that fails, or whose input is missing, leaves the stored table and its old run id as they
were, and the outcome says why, so a stale table can never carry a new run id.
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Callable, Optional

import yaml

CATALOGUE = Path("configs/results.yaml")
SECTION = "## Run id of every table"
SECTION_INTRO = (
    "Written by `parallax eval run --site <id> --all` from `configs/results.yaml`. A table this machine\n"
    "can produce carries the id of the evaluation run that last wrote it. A table from a Kaggle run keeps\n"
    "that run's id. Where a run id was never recorded, the row says so.\n\n"
    "| File | Site | Run id | Code commit |\n| --- | --- | --- | --- |\n"
)
STAMPS = ("run_id", "code_commit")
TIMEOUT_S = 3600

Runner = Callable[[list[str]], "subprocess.CompletedProcess[str]"]


def load_catalogue(path: Optional[Path] = None) -> dict[str, dict[str, Any]]:
    """The tables by file name; empty when the project has no catalogue."""
    p = path or CATALOGUE
    return (yaml.safe_load(p.read_text(encoding="utf-8")) or {}) if p.exists() else {}


def _run(args: list[str]) -> "subprocess.CompletedProcess[str]":
    return subprocess.run([sys.executable, *args], capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=TIMEOUT_S)


def _numbers(doc: dict[str, Any]) -> dict[str, Any]:
    """A table without its stamps, to tell whether producing it again changed anything."""
    return {k: v for k, v in doc.items() if k not in STAMPS}


def _write(path: Path, doc: dict[str, Any], run_id: str, commit: str) -> None:
    """Write a results file with its stamps, in the layout ``write_site_results`` uses."""
    path.write_text(json.dumps({**_numbers(doc), "run_id": run_id, "code_commit": commit}, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def _produce(entry: dict[str, Any], run: Runner) -> tuple[Optional[dict[str, Any]], str]:
    """Run a table's command into a temporary file; returns the document, or None and the reason."""
    missing = [n for n in entry.get("needs") or [] if not Path(n).exists()]
    if missing:
        return None, f"missing input {', '.join(missing)}"
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "table.json"
        try:
            done = run([str(a).replace("{out}", str(out)) for a in entry["command"]])
        except (OSError, subprocess.SubprocessError) as e:
            return None, f"{type(e).__name__}: {e}"[:300]
        if done.returncode != 0:
            last = [ln for ln in (done.stderr or done.stdout or "").splitlines() if ln.strip()]
            return None, f"exit code {done.returncode}: {last[-1] if last else 'no output'}"[:300]
        try:
            return json.loads(out.read_text(encoding="utf-8")), ""
        except (OSError, ValueError) as e:
            return None, f"the command wrote no readable table: {e}"[:300]


def refresh_tables(site_id: str, run_id: str, commit: str, results_dir: Path = Path("results"),
                   catalogue: Optional[Path] = None, run: Runner = _run) -> list[dict[str, str]]:
    """Produce or stamp every table of a site, then rewrite the README section.

    Returns one outcome per table: ``written`` (with whether its numbers changed), ``recorded`` (the
    run id of its own run) or ``kept`` (with the reason it could not be produced).
    """
    outcomes = []
    entries = load_catalogue(catalogue)
    for name, entry in entries.items():
        if site_id not in entry["sites"] and "any" not in entry["sites"]:
            continue
        path = results_dir / name
        old = json.loads(path.read_text(encoding="utf-8")) if path.exists() else None
        if entry.get("command"):
            doc, reason = _produce(entry, run)
            if doc is None:
                outcomes.append({"file": name, "status": "kept" if old else "missing", "detail": reason})
                continue
            detail = "new table" if old is None else "same numbers" if _numbers(old) == _numbers(doc) else "numbers changed"
            _write(path, doc, run_id, commit)
            outcomes.append({"file": name, "status": "written", "detail": detail})
        elif old is not None and entry.get("stamped_by"):
            outcomes.append({"file": name, "status": "recorded", "detail": f"{old.get('run_id')} by {entry['stamped_by']}"})
        elif old is None:
            outcomes.append({"file": name, "status": "missing", "detail": "its recorded run has no file here"})
        else:
            if (old.get("run_id"), old.get("code_commit")) != (entry["run_id"], entry["commit"]):
                _write(path, old, entry["run_id"], entry["commit"])
            outcomes.append({"file": name, "status": "recorded", "detail": entry["run_id"]})
    update_readme(results_dir, entries)
    return outcomes


def update_readme(results_dir: Path, entries: dict[str, dict[str, Any]]) -> None:
    """Rewrite the run id section from the files themselves, so the README cannot disagree with them."""
    rows = []
    for name, entry in sorted(entries.items()):
        path = results_dir / name
        if not path.exists():
            continue
        doc = json.loads(path.read_text(encoding="utf-8"))
        site = "none" if "any" in entry["sites"] else ", ".join(entry["sites"])
        rows.append(f"| `{name}` | {site} | {doc.get('run_id') or 'not recorded yet'} | {doc.get('code_commit') or 'not recorded yet'} |\n")
    readme = results_dir / "README.md"
    text = readme.read_text(encoding="utf-8") if readme.exists() else "# Results\n"
    body = f"{SECTION}\n\n{SECTION_INTRO}{''.join(rows)}"
    found = re.search(rf"{re.escape(SECTION)}\n.*?(?=\n## |\Z)", text, flags=re.S)
    text = text[: found.start()] + body + text[found.end():] if found else text.rstrip("\n") + "\n\n" + body
    readme.write_text(text, encoding="utf-8")
