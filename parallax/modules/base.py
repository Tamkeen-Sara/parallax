"""The module interface and the tool description the orchestrator sees."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Optional

import numpy as np

from parallax.core.schemas import Event, ObjectObservation, Observation, Tracklet


@dataclass
class ToolSpec:
    """A function the reasoning agent may call. ``fn`` returns a dict with ``result`` and ``claims``.

    Each claim is a dict with ``text``, ``topic`` (a key such as ``event_kind=fall`` used to detect
    agreement between independent sources), ``confidence``, ``direct_data`` (True when read straight
    from the store) and ``evidence_refs``.
    """

    name: str
    description: str
    parameters: dict[str, Any]
    fn: Callable[..., dict[str, Any]]
    module: str = ""

    def schema(self) -> dict[str, Any]:
        return {"name": self.name, "description": self.description, "parameters": self.parameters}


@dataclass
class FrameContext:
    camera_id: str
    frame_idx: int
    ts: float
    image: np.ndarray
    persons: list[Observation]
    objects: list[ObjectObservation]
    track_labels: dict[int, dict[str, Any]] = field(default_factory=dict)


@dataclass
class TrackletData:
    """A closed tracklet with everything modules need: the record, kept crops and signals."""

    record: Tracklet
    crops: list[np.ndarray]
    appearance: Optional[np.ndarray]
    gait: Optional[np.ndarray]
    gait_reliability: float
    appearance_reliability: float
    keypoints: list[Optional[np.ndarray]]
    boxes: list[list[float]]
    timestamps: list[float]


class Module:
    name = "base"

    def load(self, ctx) -> None:
        self.ctx = ctx

    def on_frame(self, frame: FrameContext) -> list[Event]:
        return []

    def on_tracklet_closed(self, t: TrackletData) -> None:
        return None

    def tools(self) -> list[ToolSpec]:
        return []

    def status(self) -> dict[str, Any]:
        return {"name": self.name}
