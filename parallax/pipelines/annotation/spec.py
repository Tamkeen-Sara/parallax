"""Label task specs: one YAML file per label task, so a new task needs no Python.

A spec says what unit is labelled (a clip, a tracklet, a pair of tracklets), which Event Record
fields the proposer may read, which model or rule proposes, how the judge checks, whether any
label may be accepted without a person, which review view shows it, and which quality numbers
are reported. Specs live in ``configs/annotation/tasks/``.

Two rules are enforced here, in code, rather than left to each spec author:

* Anomaly labels are never accepted automatically, whatever the spec says.
* A task may auto accept only with a ``max_false_accept`` threshold written in the spec before
  any run, and only after its judge has been measured below that threshold (plan Task 1.8).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import yaml

from parallax.core.labels import ANOMALY_CLASSES, ATTRIBUTES, IDENTITY_PAIR_JUDGEMENTS, LABEL_TYPES, NORMAL, SCHEMA_VERSION

TASK_DIR = Path("configs/annotation/tasks")
UNITS = ("frame", "crop", "tracklet", "tracklet_pair", "clip", "clip_text")
VIEWS = ("identity_pair", "attribute", "event_clip", "description", "cvat")
ROUTING_MODES = ("always_human", "auto_accept")
BACKENDS = ("rule", "transformers", "openai_compatible", "recorded")


class SpecError(ValueError):
    """A label task spec is invalid. The message names the file and the field."""


@dataclass
class ModelStep:
    """A proposer or judge: which backend and model, which prompt or rule, and its parameters."""

    backend: str
    model: str = ""
    prompt: str = ""
    rule: str = ""
    params: dict[str, Any] = field(default_factory=dict)


@dataclass
class LabelTaskSpec:
    name: str
    module: str
    unit: str
    label_type: str
    classes: list[str]
    requires: list[str]
    proposer: ModelStep
    judge: Optional[ModelStep]
    judge_rules: list[str]
    routing: str
    max_false_accept: Optional[float]
    view: str
    quality: list[str]
    schema_version: str
    path: Optional[Path] = None
    raw: dict[str, Any] = field(default_factory=dict)

    @property
    def is_anomaly(self) -> bool:
        return self.label_type == "anomaly"

    @property
    def label_space(self) -> list[str]:
        """Every value a reviewer may give, including the negative answer."""
        if self.label_type == "anomaly":
            return [*self.classes, NORMAL] if NORMAL not in self.classes else list(self.classes)
        return list(self.classes)


def _step(raw: Any, where: str) -> Optional[ModelStep]:
    if raw is None:
        return None
    if not isinstance(raw, dict) or raw.get("backend") not in BACKENDS:
        raise SpecError(f"{where}: backend must be one of {BACKENDS}")
    step = ModelStep(str(raw["backend"]), str(raw.get("model", "")), str(raw.get("prompt", "")),
                     str(raw.get("rule", "")), dict(raw.get("params") or {}))
    if step.backend == "rule" and not step.rule:
        raise SpecError(f"{where}: a rule backend needs 'rule', the name of a registered rule")
    if step.backend in ("transformers", "openai_compatible") and not (step.model and step.prompt):
        raise SpecError(f"{where}: a model backend needs 'model' and 'prompt' (a file in configs/annotation/prompts)")
    return step


def _default_classes(label_type: str) -> list[str]:
    if label_type == "anomaly":
        return sorted(ANOMALY_CLASSES)
    if label_type == "identity_pair":
        return list(IDENTITY_PAIR_JUDGEMENTS)
    return []


def parse_spec(raw: dict[str, Any], where: str = "spec") -> LabelTaskSpec:
    for key in ("name", "module", "unit", "label_type", "proposer", "view", "schema_version"):
        if key not in raw:
            raise SpecError(f"{where}: missing required field {key!r}")
    if raw["unit"] not in UNITS:
        raise SpecError(f"{where}: unit must be one of {UNITS}")
    if raw["label_type"] not in LABEL_TYPES:
        raise SpecError(f"{where}: label_type must be one of {LABEL_TYPES}")
    if raw["view"] not in VIEWS:
        raise SpecError(f"{where}: view must be one of {VIEWS}")
    if str(raw["schema_version"]) != SCHEMA_VERSION:
        raise SpecError(f"{where}: written for label schema {raw['schema_version']!r}, current is {SCHEMA_VERSION!r}")
    classes = [str(c) for c in (raw.get("classes") or _default_classes(raw["label_type"]))]
    if raw["label_type"] == "anomaly":
        bad = [c for c in classes if c not in ANOMALY_CLASSES and c != NORMAL]
        if bad:
            raise SpecError(f"{where}: anomaly classes {bad} are not in the label schema")
    if raw["label_type"] == "attributes":
        attr = raw.get("attribute")
        if attr not in ATTRIBUTES:
            raise SpecError(f"{where}: an attributes task names one schema 'attribute', got {attr!r}")
        allowed = ATTRIBUTES[attr]
        if allowed is not None:
            classes = classes or list(allowed)
            bad = [c for c in classes if c not in allowed]
            if bad:
                raise SpecError(f"{where}: values {bad} are not allowed for attribute {attr}")
    routing = (raw.get("routing") or {}).get("mode", "always_human")
    if routing not in ROUTING_MODES:
        raise SpecError(f"{where}: routing.mode must be one of {ROUTING_MODES}")
    max_fa = (raw.get("routing") or {}).get("max_false_accept")
    if raw["label_type"] == "anomaly" and routing != "always_human":
        raise SpecError(f"{where}: anomaly labels are never accepted automatically; routing.mode must be always_human")
    if routing == "auto_accept" and max_fa is None:
        raise SpecError(f"{where}: auto_accept needs routing.max_false_accept, fixed before any run")
    judge = raw.get("judge") or {}
    return LabelTaskSpec(
        name=str(raw["name"]), module=str(raw["module"]), unit=str(raw["unit"]), label_type=str(raw["label_type"]),
        classes=classes, requires=[str(r) for r in raw.get("requires") or []],
        proposer=_step(raw["proposer"], f"{where} proposer"), judge=_step(judge.get("model"), f"{where} judge"),
        judge_rules=[str(r) for r in judge.get("rules") or []], routing=routing,
        max_false_accept=float(max_fa) if max_fa is not None else None, view=str(raw["view"]),
        quality=[str(q) for q in raw.get("quality") or []], schema_version=str(raw["schema_version"]), raw=raw,
    )


def load_spec(path: str | Path) -> LabelTaskSpec:
    p = Path(path)
    spec = parse_spec(yaml.safe_load(p.read_text(encoding="utf-8")) or {}, p.name)
    spec.path = p
    return spec


def load_specs(folder: str | Path = TASK_DIR) -> dict[str, LabelTaskSpec]:
    specs: dict[str, LabelTaskSpec] = {}
    for p in sorted(Path(folder).glob("*.yaml")):
        s = load_spec(p)
        if s.name in specs:
            raise SpecError(f"{p.name}: task name {s.name!r} is used twice")
        specs[s.name] = s
    return specs
