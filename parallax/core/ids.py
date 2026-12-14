"""Ids derived from what they name.

An id built from the content it names (camera, kind, track, footage time) comes out the same every
time the same footage is processed. That is what makes two runs comparable and lets a second pass
over stored footage be recognised instead of stored twice. Random ids are kept only for things that
are not derived from footage, such as an operator's question or an upload.
"""

from __future__ import annotations

import hashlib
from typing import Any


def stable_id(prefix: str, *parts: Any) -> str:
    """``prefix`` plus 12 hex characters of a hash of ``parts``. Floats are written to the
    millisecond, so the same footage time always gives the same text."""
    text = "|".join(f"{p:.3f}" if isinstance(p, float) else str(p) for p in parts)
    return f"{prefix}-{hashlib.sha256(text.encode()).hexdigest()[:12]}"
