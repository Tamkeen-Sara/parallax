"""The evaluation registry: every suite is a YAML file in ``configs/suites/``.

The design follows lm-evaluation-harness: a suite declares what to evaluate (module and
component), on which data, with which evaluator function, which metrics to report and which
pass marks to apply. Adding an experiment means adding a YAML file, not editing the runner.

Required keys: ``name``, ``module``, ``evaluator``. Optional keys: ``component``, ``data``,
``metrics``, ``pass_marks``, ``pass_mark_reasons`` (one sentence per pass mark saying why it
sits where it does), ``gate`` (default false), ``regression_tolerance`` (default 0.01),
``tags``, ``selector`` (registry version to evaluate when no override is given),
``lower_is_better`` (metric names), ``description``, ``sites`` (site ids this suite's result
means something for; empty or absent means every site, which fits a suite that gates a model
component on public benchmark data rather than testing one site's footage. A suite still runs
wherever it is named explicitly; ``sites`` only governs what a site's own Evaluation tab lists
without being asked, so a site is never shown a gate that nothing on it has actually been
checked against).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Iterable, Optional

import yaml

REQUIRED_KEYS = ("name", "module", "evaluator")


class SuiteError(ValueError):
    pass


def default_suites_dir() -> Path:
    """``configs/suites`` under the working directory, or under the repository as a fallback."""
    cwd = Path.cwd() / "configs" / "suites"
    if cwd.is_dir():
        return cwd
    return Path(__file__).resolve().parents[3] / "configs" / "suites"


def normalise_suite(raw: dict[str, Any], source: Optional[Path] = None) -> dict[str, Any]:
    missing = [k for k in REQUIRED_KEYS if not raw.get(k)]
    if missing:
        raise SuiteError(f"suite {source or raw.get('name')} is missing {missing}")
    s = dict(raw)
    s.setdefault("component", None)
    s.setdefault("data", {})
    s.setdefault("metrics", list((s.get("pass_marks") or {}).keys()))
    s["pass_marks"] = dict(s.get("pass_marks") or {})
    s["pass_mark_reasons"] = {str(k): str(v) for k, v in (s.get("pass_mark_reasons") or {}).items()}
    stray = sorted(set(s["pass_mark_reasons"]) - set(s["pass_marks"]))
    if stray:
        raise SuiteError(f"suite {source or raw.get('name')} gives reasons for metrics without a pass mark: {stray}")
    s["gate"] = bool(s.get("gate", False))
    s["regression_tolerance"] = float(s.get("regression_tolerance", 0.01))
    s["tags"] = list(s.get("tags") or [])
    s["sites"] = list(s.get("sites") or [])
    s["lower_is_better"] = list(s.get("lower_is_better") or [])
    s["_source"] = str(source) if source else None
    return s


def load_suites(suites_dir: Optional[str | Path] = None) -> list[dict[str, Any]]:
    d = Path(suites_dir) if suites_dir else default_suites_dir()
    if not d.is_dir():
        return []
    suites = []
    names: dict[str, str] = {}
    for p in sorted(d.glob("*.yaml")) + sorted(d.glob("*.yml")):
        raw = yaml.safe_load(p.read_text()) or {}
        s = normalise_suite(raw, p)
        if s["name"] in names:
            raise SuiteError(f"duplicate suite name '{s['name']}' in {p} and {names[s['name']]}")
        names[s["name"]] = str(p)
        suites.append(s)
    return suites


def filter_suites(suites: Iterable[dict[str, Any]], names: Optional[Iterable[str]] = None,
                  module: Optional[str] = None, component: Optional[str] = None,
                  tags: Optional[Iterable[str]] = None, gate_only: bool = False,
                  site: Optional[str] = None) -> list[dict[str, Any]]:
    names = set(names or [])
    tags = set(tags or [])
    out = []
    for s in suites:
        if names and s["name"] not in names and Path(s.get("_source") or "").stem not in names:
            continue
        if module and s["module"] != module:
            continue
        if component and s.get("component") != component:
            continue
        if tags and not tags & set(s["tags"]):
            continue
        if gate_only and not s["gate"]:
            continue
        # site is for listing, not running: an explicit name or filter above still reaches a
        # suite whose own sites list leaves a given site out.
        if site and not names and s["sites"] and site not in s["sites"]:
            continue
        out.append(s)
    return out
