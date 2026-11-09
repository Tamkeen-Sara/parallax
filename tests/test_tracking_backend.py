"""ByteTrack must really be the person tracker; a silent fallback once cost the demo most of its identity quality."""

from __future__ import annotations

import sys
import types

import pytest

from parallax.perception import tracking
from parallax.perception.tracking import PersonTracker


def test_bytetrack_is_used_when_asked_for():
    pytest.importorskip("supervision")
    t = PersonTracker("bytetrack")
    assert t.backend == "bytetrack", f"fell back to the IoU tracker: {t.fallback_reason}"


def test_missing_bytetrack_falls_back_loudly(monkeypatch):
    fake = types.ModuleType("supervision")
    fake.__version__ = "0.31.5"
    monkeypatch.setitem(sys.modules, "supervision", fake)
    with pytest.warns(RuntimeWarning, match="no ByteTrack"):
        t = PersonTracker("bytetrack")
    assert t.backend == "iou" and "supervision<0.31" in t.fallback_reason


def test_iou_backend_asked_for_is_quiet(recwarn):
    assert PersonTracker("iou").backend == "iou"
    assert not [w for w in recwarn if issubclass(w.category, RuntimeWarning)]
    assert tracking.IoUTracker  # the fallback itself is still available
