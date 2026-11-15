"""CVAT label menu, built from the label schema so the two cannot drift apart.

Every annotator sees the same fixed choices. A person box carries only a visibility choice, and an object box
carries the object class from the schema. The identity id is a hidden attribute that `cvat.py` fills with the
Stage 1 track id so that corrected tracks stay linked to the tracks they came from. Free text is avoided on
purpose, because free text is what makes two annotators disagree.

    python -m parallax.pipelines.annotation.cvat_labels configs/annotation/cvat/person_track.json
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from parallax.core.labels import OBJECT_CLASSES, SCHEMA_VERSION
from parallax.pipelines.annotation.cvat import ID_ATTRIBUTE

VISIBILITY = ("visible", "partly_hidden", "mostly_hidden")


def _select(name: str, values: tuple[str, ...], default: str) -> dict:
    return {"name": name, "mutable": True, "input_type": "select", "default_value": default, "values": list(values)}


def cvat_labels() -> list[dict]:
    """Labels in the JSON form of CVAT's raw label constructor."""
    return [
        {"name": "person", "color": "#2f6fdb", "type": "rectangle", "attributes": [
            _select("visibility", VISIBILITY, "visible"),
            {"name": ID_ATTRIBUTE, "mutable": False, "input_type": "text", "default_value": "", "values": []},
        ]},
        {"name": "object", "color": "#d98c1f", "type": "rectangle", "attributes": [
            _select("object_class", OBJECT_CLASSES, "other"),
        ]},
    ]


def main() -> int:
    out = Path(sys.argv[1])
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(cvat_labels(), indent=2) + "\n", encoding="utf-8")
    print(f"wrote {out} for label schema {SCHEMA_VERSION}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
