"""Prometheus text exposition format without the prometheus_client dependency.

``prometheus_text`` turns a (possibly nested) dict of numbers into the plain-text format that
Prometheus scrapes from ``/metrics``. Nested keys are joined with underscores. A nested dict
whose keys are not valid metric names (for example ``{"tier_counts": {"1": 10, "2": 3}}``) is
written as one metric with a ``key`` label instead, which is the idiomatic Prometheus shape.
Booleans become 0 or 1; strings, lists and None are skipped.
"""

from __future__ import annotations

import math
import re
from typing import Any, Optional

_NAME_OK = re.compile(r"^[a-zA-Z_:][a-zA-Z0-9_:]*$")


def _name(text: str) -> str:
    n = re.sub(r"[^a-zA-Z0-9_:]", "_", text)
    if not n or not re.match(r"[a-zA-Z_:]", n[0]):
        n = "_" + n
    return n


def _label_value(v: Any) -> str:
    return str(v).replace("\\", "\\\\").replace("\n", "\\n").replace('"', '\\"')


def _num(v: Any) -> Optional[str]:
    if isinstance(v, bool):
        return "1" if v else "0"
    if isinstance(v, (int, float)):
        f = float(v)
        if math.isnan(f):
            return "NaN"
        if math.isinf(f):
            return "+Inf" if f > 0 else "-Inf"
        return repr(int(v)) if isinstance(v, int) else repr(f)
    return None


def prometheus_text(metrics: dict[str, Any], prefix: str = "parallax_", labels: Optional[dict[str, Any]] = None,
                    help_text: Optional[dict[str, str]] = None) -> str:
    """Render ``metrics`` as Prometheus text. ``labels`` are attached to every sample."""
    base = dict(labels or {})
    families: dict[str, list[tuple[dict[str, Any], str]]] = {}

    def walk(obj: dict[str, Any], path: str) -> None:
        for k, v in obj.items():
            if isinstance(v, dict):
                if v and all(not _NAME_OK.match(str(kk)) for kk in v):
                    name = _name(prefix + path + str(k))
                    for kk, vv in v.items():
                        val = _num(vv)
                        if val is not None:
                            families.setdefault(name, []).append(({**base, "key": kk}, val))
                else:
                    walk(v, f"{path}{k}_")
                continue
            val = _num(v)
            if val is None:
                continue
            families.setdefault(_name(prefix + path + str(k)), []).append((dict(base), val))

    walk(metrics, "")
    lines = []
    for name in sorted(families):
        if help_text and name in help_text:
            lines.append(f"# HELP {name} {help_text[name]}")
        lines.append(f"# TYPE {name} gauge")
        for lab, val in families[name]:
            if lab:
                inner = ",".join(f'{_name(str(k))}="{_label_value(v)}"' for k, v in sorted(lab.items()))
                lines.append(f"{name}{{{inner}}} {val}")
            else:
                lines.append(f"{name} {val}")
    return "\n".join(lines) + "\n"
