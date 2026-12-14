"""Writing an evaluation run on a real site into ``results/`` (task A1 of Phase A).

``parallax eval run --site <id>`` on a site listed in ``configs/sites/index.yaml`` calls
:func:`write_site_results` after the run. It writes ``results/eval_<site id>.json`` in the format
every results table uses (title, module, description, source, notes, tables) and keeps one row per
site in the "Evaluation runs per site" section of ``results/README.md``, naming the run id and the
code commit, so every number on the Results page can be traced back to the run that produced it.

Only real sites are written. The synthetic demo is not in the index, and the orchestrator suite
already leaves out cases closed by the scripted planner, so neither reaches ``results/``.
"""

from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path
from typing import Any, Optional

# Suites with these tags run on synthetic footage or the demo, so a site's results never include them.
NOT_RESULT_TAGS = {"synthetic", "demo"}

SECTION = "## Evaluation runs per site"
SECTION_INTRO = (
    "Written by `parallax eval run --site <id>` on each site of `configs/sites/index.yaml`. A suite\n"
    "without its data or bundle on this machine is listed as not scored, with the reason.\n\n"
    "| File | Site | Run id | Code commit | Suites scored |\n| --- | --- | --- | --- | --- |\n"
)


def code_commit(cwd: Optional[Path] = None) -> str:
    """The short commit of the working tree, or "unknown" outside a git checkout."""
    try:
        out = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=cwd, capture_output=True, text=True, timeout=10)
        return out.stdout.strip() or "unknown"
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def _value(v: Any) -> Any:
    if isinstance(v, float):
        return round(v, 4)
    return v


def site_table(site_id: str, result: dict[str, Any], commit: str, left_out: Optional[list[str]] = None) -> dict[str, Any]:
    """One results document for a run: a row per metric of each scored suite, a row per unscored suite."""
    rows: list[list[Any]] = []
    scored = 0
    for r in result["results"]:
        status = r.get("status")
        if status in ("pass", "fail"):
            scored += 1
            marks = r.get("pass_marks") or {}
            for k, v in (r.get("metrics") or {}).items():
                if isinstance(v, bool) or not isinstance(v, (int, float)):
                    continue
                rows.append([r["suite"], k, _value(v), marks.get(k, "reported only"),
                             ("pass" if r["checks"][k]["ok"] else "fail") if k in (r.get("checks") or {}) else "not gated",
                             r.get("bundle_version") or "no bundle"])
        else:
            rows.append([r["suite"], "not scored", "", "", str(r.get("reason") or status), r.get("bundle_version") or "no bundle"])
    return {
        "title": f"Evaluation suites on site {site_id}",
        "module": "evaluation",
        "description": f"Every evaluation suite run against site {site_id}: its store, its cases and its pinned bundles.",
        "source": f"parallax eval run --site {site_id}, run {result['run_id']}, code commit {commit}",
        "run_id": result["run_id"],
        "site": site_id,
        "suites_scored": scored,
        "notes": [
            "Cases closed by the scripted planner are left out of the orchestrator suite (CLAUDE.md rule 6).",
            "A suite marked not scored lacked its data or bundle on the machine that ran it; the reason is in the Result column.",
            *([f"Left out because they run on synthetic footage or the demo, which are never results: {', '.join(left_out)}."] if left_out else []),
        ],
        "tables": [{
            "title": f"Run {result['run_id']}",
            "columns": ["Suite", "Metric", "Value", "Pass mark", "Result", "Bundle version"],
            "rows": rows,
        }],
    }


def update_readme(readme: Path, site_id: str, file_name: str, run_id: str, commit: str, scored: int, total: int) -> None:
    """Keep one row per site in the README section, replacing the site's previous row."""
    text = readme.read_text(encoding="utf-8") if readme.exists() else "# Results\n"
    row = f"| `{file_name}` | {site_id} | `{run_id}` | `{commit}` | {scored} of {total} |\n"
    if SECTION not in text:
        text = text.rstrip("\n") + f"\n\n{SECTION}\n\n{SECTION_INTRO}{row}"
    else:
        head, _, rest = text.partition(SECTION)
        # The section runs until the next heading of the same level, or the end of the file.
        m = re.search(r"\n## ", rest)
        body, tail = (rest[: m.start() + 1], rest[m.start() + 1:]) if m else (rest, "")
        rows = [ln + "\n" for ln in body.splitlines() if ln.startswith("| `eval_") and f"| {site_id} |" not in ln]
        rows = sorted(rows + [row])
        text = head + SECTION + "\n\n" + SECTION_INTRO + "".join(rows) + ("\n" + tail if tail else "")
    readme.write_text(text, encoding="utf-8")


def write_site_results(site_id: str, result: dict[str, Any], results_dir: Path = Path("results"), commit: Optional[str] = None,
                       left_out: Optional[list[str]] = None) -> Path:
    """Write ``results/eval_<site id>.json`` and the site's row of ``results/README.md``; returns the file."""
    commit = commit or code_commit()
    doc = site_table(site_id, result, commit, left_out)
    results_dir.mkdir(parents=True, exist_ok=True)
    out = results_dir / f"eval_{site_id}.json"
    out.write_text(json.dumps(doc, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    update_readme(results_dir / "README.md", site_id, out.name, result["run_id"], commit, doc["suites_scored"], len(result["results"]))
    return out
