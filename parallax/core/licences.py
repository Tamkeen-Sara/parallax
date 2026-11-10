"""The licence register and the check that every named component is in it.

``docs/LICENCES.md`` lists every model, tool and dataset the project uses, with its licence and a
tag: ``product`` (Apache, MIT, BSD or similar) or ``research`` (academic only, non-commercial, GPL
or AGPL). The product build loads ``product`` components only. Each register row starts with one
or more backticked ids, the names configs and manifests use for that component, so the check can
match ``market1501`` in a training config and ``Market-1501`` in the register.

``check_components`` collects the component names that site files, data manifests, label
mappings, training configs, annotation task specs and bundle manifests mention, and reports every one that is missing
from the register. Names for the platform's own code (stand-ins such as ``motion`` or
``histogram``) are listed in ``INTERNAL`` and need no row.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Optional

import yaml

TAGS = ("product", "research")
INTERNAL = frozenset({"motion", "sidecar", "iou", "none", "histogram", "auto", "bundle", "synthetic", "tiny-test",
                      "scripted", "replay", "scripted-offline-planner"})
HOSTED_OR_LOCAL_MODEL_PROVIDERS = ("anthropic", "groq", "openai_compatible")
DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


@dataclass
class RegisterEntry:
    ids: list[str]
    name: str
    version: str
    licence: str
    tag: str
    used_in: str
    checked: str

    @property
    def verified(self) -> bool:
        return bool(DATE_RE.match(self.checked))


def _cells(line: str) -> list[str]:
    return [c.strip() for c in line.strip().strip("|").split("|")]


def load_register(path: str | Path) -> dict[str, RegisterEntry]:
    """Parse the register tables. Returns lower-case id to entry; raises on a malformed row."""
    out: dict[str, RegisterEntry] = {}
    for n, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        if not line.startswith("| `"):
            continue
        cells = _cells(line)
        if len(cells) != 7:
            raise ValueError(f"{path}:{n}: a register row needs 7 columns, found {len(cells)}")
        ids = re.findall(r"`([^`]+)`", cells[0])
        entry = RegisterEntry(ids, *cells[1:])
        if entry.tag not in TAGS:
            raise ValueError(f"{path}:{n}: tag must be one of {TAGS}, found {entry.tag!r}")
        if not (entry.verified or entry.checked == "unverified"):
            raise ValueError(f"{path}:{n}: checked must be a date (YYYY-MM-DD) or 'unverified'")
        for i in ids:
            key = i.lower()
            if key in out:
                raise ValueError(f"{path}:{n}: id {i!r} appears twice in the register")
            out[key] = entry
    return out


def _yaml(p: Path) -> Any:
    return yaml.safe_load(p.read_text(encoding="utf-8")) or {}


def _site_components(data: dict[str, Any]) -> set[str]:
    names: set[str] = set()
    per = data.get("perception") or {}
    for key in ("detector", "fallback_detector", "pose", "tracker"):
        if per.get(key):
            names.add(str(per[key]))
    agent = data.get("agent") or {}
    if agent.get("provider", "scripted") in HOSTED_OR_LOCAL_MODEL_PROVIDERS and agent.get("model"):
        names.add(str(agent["model"]))
    if agent.get("fallback_provider") in HOSTED_OR_LOCAL_MODEL_PROVIDERS and agent.get("fallback_model"):
        names.add(str(agent["fallback_model"]))
    if agent.get("vlm_base_url"):
        names.add(str(agent.get("vlm_model", "Qwen/Qwen3-VL-2B-Instruct")))
    return names


def _dataset_names(items: Any) -> set[str]:
    out: set[str] = set()
    for d in items or []:
        name = d.get("name") if isinstance(d, dict) else d
        if name:
            out.add(str(name))
    return out


def collect_components(root: str | Path, bundle_manifests: Iterable[str | Path] = ()) -> dict[str, set[str]]:
    """Component name to the set of files that mention it."""
    root = Path(root)
    found: dict[str, set[str]] = {}

    def add(names: Iterable[str], where: Path) -> None:
        for n in names:
            found.setdefault(n, set()).add(where.relative_to(root).as_posix() if where.is_relative_to(root) else str(where))

    for p in sorted((root / "configs" / "sites").glob("*.yaml")):
        add(_site_components(_yaml(p)), p)
    for p in sorted((root / "configs" / "data").glob("*.yaml")):
        data = _yaml(p)
        add(_dataset_names(data.get("datasets")), p)
        add({str(v["dataset"]) for v in data.get("videos") or [] if isinstance(v, dict) and v.get("dataset")}, p)
    for p in sorted((root / "configs" / "data" / "mappings").glob("*.yaml")):
        add({str(_yaml(p).get("dataset"))}, p)
    for p in sorted((root / "configs" / "training").glob("*.yaml")):
        data = _yaml(p)
        add({str(data["backbone"])} if data.get("backbone") else set(), p)
        add(_dataset_names(data.get("datasets")), p)
    for p in sorted((root / "configs" / "annotation" / "tasks").glob("*.yaml")):
        data = _yaml(p)
        steps = [data.get("proposer") or {}, (data.get("judge") or {}).get("model") or {}]
        add({str(s["model"]) for s in steps if isinstance(s, dict) and s.get("backend") in ("transformers", "openai_compatible") and s.get("model")}, p)
    for p in bundle_manifests:
        p = Path(p)
        m = json.loads(p.read_text(encoding="utf-8"))
        training = m.get("training") or {}
        add(_dataset_names(training.get("datasets") if isinstance(training.get("datasets"), list) else []), p)
        add({str(training["backbone"])} if training.get("backbone") else set(), p)
        add({str(c) for c in (m.get("licence") or {}).get("components", []) if isinstance(m.get("licence"), dict)}, p)
    return found


def check_components(root: str | Path, register: Optional[str | Path] = None,
                     bundle_manifests: Iterable[str | Path] = ()) -> dict[str, list[str]]:
    """Components named somewhere but missing from the register, with where each is named."""
    root = Path(root)
    entries = load_register(register or root / "docs" / "LICENCES.md")
    missing: dict[str, list[str]] = {}
    for name, where in collect_components(root, bundle_manifests).items():
        if name.lower() in INTERNAL or name.lower() in entries:
            continue
        missing[name] = sorted(where)
    return dict(sorted(missing.items()))
