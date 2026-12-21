"""Attribute filters for Module 3: what a person wears or carries (Phase A M3, C9).

A ``search/attributes`` bundle holds an ONNX model that maps person crops to one probability per
PA-100K attribute, the list of attributes that search may filter on with the plain words each one
answers to (``io.search_attributes``), and one threshold per attribute in ``calibration.json``,
chosen on the validation split. A tracklet keeps the mean probability over its crops, so a filter
can be applied later with any threshold, and the stored value says how sure the model was.

Attire is a search attribute. Nothing in this file raises an alert. The bundle also carries a sex
attribute, "Female" (team decision, 21 December 2026, to let a query such as "a woman in a white
shirt" match on the person described): its threshold is the untuned PA-100K default of 0.5, not
grid-searched on a validation split the way the attire thresholds are, because that split was never
labelled for sex when the attire thresholds were chosen; see eval.json's per_attribute for which
attributes do have a tuned threshold. There is still no age attribute for search.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Optional

import numpy as np

from parallax.core.onnx import onnx_providers


class OnnxAttributes:
    def __init__(self, bundle_dir: Path):
        import onnxruntime as ort

        m = json.loads((bundle_dir / "manifest.json").read_text())
        io, pre = m.get("io", {}), m.get("preprocess", {})
        self.session = ort.InferenceSession(str(bundle_dir / io.get("model", "attributes.onnx")), providers=onnx_providers())
        self.input = io.get("input") or self.session.get_inputs()[0].name
        self.names: list[str] = list(io["attributes"])
        self.search_terms: dict[str, str] = dict(io.get("search_attributes") or {})
        cal = json.loads((bundle_dir / "calibration.json").read_text()) if (bundle_dir / "calibration.json").exists() else {}
        self.thresholds: dict[str, float] = {k: float(v) for k, v in (cal.get("thresholds") or {}).items()}
        self.size = tuple(pre.get("input_size", [256, 128]))
        self.mean = pre.get("mean", [0.485, 0.456, 0.406])
        self.std = pre.get("std", [0.229, 0.224, 0.225])
        self.resize_mode = pre.get("resize_mode", "stretch")
        self.name = f"bundle:{m['name']}@{m['version']}"

    def probabilities(self, crops: list[np.ndarray]) -> np.ndarray:
        """One row per crop and one column per model attribute (``self.names``), as probabilities."""
        from parallax.modules.search.module import preprocess_crops

        x = preprocess_crops(crops, self.size, self.mean, self.std, self.resize_mode)
        return self.session.run(None, {self.input: x})[0]

    def predict(self, crops: list[np.ndarray]) -> dict[str, float]:
        """Mean probability per search attribute over the crops of one tracklet. "Male" is not a
        model output; it is 1 minus "Female" so a query can ask for either sex with the same
        threshold comparison as every other attribute."""
        p = self.probabilities(crops).mean(0)
        out = {n: round(float(p[i]), 4) for i, n in enumerate(self.names) if n in self.search_terms}
        if "Female" in out and "Male" in self.search_terms:
            out["Male"] = round(1.0 - out["Female"], 4)
        return out

    def threshold(self, name: str) -> float:
        return self.thresholds.get(name, 0.5)


def parse_attributes(text: str, terms: dict[str, str]) -> list[str]:
    """The attributes a query names, by the plain words of ``terms`` (attribute to words).

    Longer phrases are matched first, so "long coat" is not also read as a bare "coat", and a word
    matches only as a whole word ("hat" is not found inside "that").
    """
    text = text.lower()
    found: list[str] = []
    for name, words in sorted(terms.items(), key=lambda kv: -len(kv[1])):
        pattern = r"\b" + r"\s+".join(map(re.escape, words.lower().split())) + r"s?\b"
        if re.search(pattern, text):
            found.append(name)
            text = re.sub(pattern, " ", text)
    return found


def attribute_filter(doc: dict[str, Any], wanted: list[str], model: Optional[OnnxAttributes]) -> tuple[bool, float, list[str]]:
    """Whether a tracklet passes every wanted attribute, the mean probability of those attributes,
    and the words that matched. A tracklet scored before the attribute model existed never passes."""
    probs = (doc.get("attributes") or {}).get("pedestrian") or {}
    if not wanted:
        return True, 1.0, []
    if model is None or not probs:
        return False, 0.0, []
    vals = [float(probs.get(n, 0.0)) for n in wanted]
    ok = all(v >= model.threshold(n) for n, v in zip(wanted, vals))
    return ok, float(np.mean(vals)), [model.search_terms.get(n, n) for n in wanted]
