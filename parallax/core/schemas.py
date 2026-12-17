"""Shared data contracts.

Every module, pipeline and the web application speaks these types. The tracklet id is the
join key between modules: Module 1 decides whether a tracklet's behaviour is anomalous,
Module 2 decides who it is, Module 3 indexes it for text search, and the orchestrator and
the activity log refer to it. Because all three modules attach their outputs to the same
tracklet id, modules trained on different public datasets still operate on the same video.
"""

from __future__ import annotations

from datetime import datetime
from enum import Enum
from typing import Any, Optional

from pydantic import BaseModel, Field


class BBox(BaseModel):
    x1: float
    y1: float
    x2: float
    y2: float

    @property
    def w(self) -> float:
        return max(0.0, self.x2 - self.x1)

    @property
    def h(self) -> float:
        return max(0.0, self.y2 - self.y1)

    @property
    def area(self) -> float:
        return self.w * self.h

    def as_list(self) -> list[float]:
        return [self.x1, self.y1, self.x2, self.y2]


class Camera(BaseModel):
    camera_id: str
    name: str
    site: str = "demo"
    location: str = ""
    source: str = Field(description="RTSP URL or path to a video file")
    start_time: Optional[datetime] = Field(
        default=None, description="Wall-clock time of frame 0 for recorded files"
    )
    fps_override: Optional[float] = None
    frame_size: Optional[tuple[int, int]] = Field(
        default=None,
        description=(
            "Width and height every decoded frame is resized to. A reduced display copy of a recording (a proxy built "
            "with its perception cache) sets the original size here, so its frames are in the coordinates the cache uses"
        ),
    )
    clock_offset_s: float = Field(
        default=0.0,
        description=(
            "Seconds added to this camera's recorded time to give true time, so a camera whose clock runs 40 s "
            "behind has +40. Set per camera in the site's clock offsets file. Applies to recorded files only"
        ),
    )


class Observation(BaseModel):
    """One person in one sampled frame, produced once by shared perception."""

    camera_id: str
    frame_idx: int
    ts: float = Field(description="Unix seconds")
    local_track_id: int
    bbox: BBox
    score: float
    keypoints: Optional[list[list[float]]] = Field(
        default=None, description="COCO-17 keypoints as [x, y, confidence]"
    )
    gt_identity: Optional[str] = Field(
        default=None, description="Ground truth identity when the source provides it (evaluation only)"
    )


class ObjectObservation(BaseModel):
    """A non-person object, used by the abandoned-object track rule."""

    camera_id: str
    frame_idx: int
    ts: float
    local_track_id: int
    bbox: BBox
    label: str
    score: float


class IdentityVerdictKind(str, Enum):
    known = "known"
    unknown = "unknown"
    ambiguous = "ambiguous"


class ChannelScores(BaseModel):
    appearance: Optional[float] = None
    gait: Optional[float] = None
    face: Optional[float] = None
    fused: Optional[float] = None
    appearance_weight: float = 1.0
    gait_weight: float = 0.0
    face_weight: float = 0.0
    route: str = "appearance"


class IdentityVerdict(BaseModel):
    tracklet_id: str
    verdict: IdentityVerdictKind
    global_id: Optional[str] = None
    score: float = 0.0
    margin: float = 0.0
    channels: ChannelScores = Field(default_factory=ChannelScores)
    candidates: list[tuple[str, float]] = Field(default_factory=list)
    reason: str = ""
    reliability: float = Field(default=1.0, description="How far the evidence behind this verdict can be trusted, between 0 and 1")
    companion_supported: bool = Field(default=False, description="True when the companion prior lifted this verdict from ambiguous to known")
    companion: Optional[dict] = Field(
        default=None,
        description="The anchor tracklet and the edge strength behind a companion supported verdict; kept in the event log, never shown to operators",
    )


class Tracklet(BaseModel):
    tracklet_id: str
    camera_id: str
    local_track_id: int
    start_ts: float
    end_ts: float
    n_frames: int
    n_kept_crops: int = 0
    mean_score: float = 0.0
    visibility: float = 1.0
    walking_frames: int = 0
    global_id: Optional[str] = None
    verdict: Optional[IdentityVerdictKind] = None
    thumb_ref: Optional[str] = None
    crop_refs: list[str] = Field(default_factory=list)
    gt_identity: Optional[str] = None
    attributes: dict[str, Any] = Field(default_factory=dict)


class Severity(str, Enum):
    info = "info"
    low = "low"
    medium = "medium"
    high = "high"
    critical = "critical"


class EventStatus(str, Enum):
    flagged = "flagged"  # Tier 1 raised it
    confirmed = "confirmed"  # Tier 2 confident harm, alert sent
    closed_normal = "closed_normal"  # Tier 2 confident normal
    escalated = "escalated"  # sent to Tier 3
    resolved = "resolved"  # Tier 3 verdict reached
    insufficient = "insufficient"  # Tier 3 abstained, routed to a person
    unknown_kind = "unknown_kind"  # kept for operator naming


class Event(BaseModel):
    event_id: str
    kind: str = Field(description="fall, fight, abandoned_object, unusual_motion, ...")
    camera_id: str
    ts_start: float
    ts_end: float
    frame_idx: int
    tracklet_ids: list[str] = Field(default_factory=list)
    object_track_ids: list[int] = Field(default_factory=list)
    score: float = 0.0
    severity: Severity = Severity.medium
    tier: int = 1
    status: EventStatus = EventStatus.flagged
    source_module: str = "anomaly"
    evidence_refs: list[str] = Field(default_factory=list)
    payload: dict[str, Any] = Field(default_factory=dict)


class Verdict(str, Enum):
    normal = "normal"
    abnormal = "abnormal"
    insufficient = "insufficient"
    unknown_kind = "unknown_kind"
    answer = "answer"


class ClaimStatus(str, Enum):
    candidate = "candidate"
    verified = "verified"
    rejected = "rejected"
    unclear = "unclear"


class Claim(BaseModel):
    claim_id: str
    text: str
    source: str = Field(description="Tool or data source that produced the claim")
    topic: str = Field(default="", description="key=value used to detect agreement between independent sources")
    direct_data: bool = Field(default=False, description="Read directly from the store")
    confidence: float = 0.0
    evidence_refs: list[str] = Field(default_factory=list)
    status: ClaimStatus = ClaimStatus.candidate
    supports: list[str] = Field(default_factory=list, description="Other claim ids that agree")
    detail: dict[str, Any] = Field(
        default_factory=dict, description="Structured data behind the claim's text, for a chart or timeline instead of dense prose"
    )


class Case(BaseModel):
    case_id: str
    origin: str = Field(description="event or question")
    event_id: Optional[str] = None
    question: Optional[str] = None
    opened_at: float
    closed_at: Optional[float] = None
    verdict: Optional[Verdict] = None
    severity: Optional[Severity] = None
    explanation: list[dict[str, Any]] = Field(
        default_factory=list, description="Sentences, each with cited claim ids"
    )
    claims: list[Claim] = Field(default_factory=list)
    rounds: int = 0
    cost_usd: float = 0.0
    model: str = ""
    guardrail_notes: list[str] = Field(default_factory=list)
    ablation: str = Field(default="none", description="The agent ablation the case ran under (AgentConfig.ablation); none on a live site")
    log_head: Optional[str] = Field(default=None, description="Hash of the last log record of the case")


class ActivityEntry(BaseModel):
    camera_id: str
    window_start: float
    window_end: float
    global_id: Optional[str]
    tracklet_id: str
    first_seen: float
    frame_ref: Optional[str] = None


class ActivitySummary(BaseModel):
    camera_id: str
    window_start: float
    window_end: float
    persons: int
    events: int
    text: str
    detail_hash: str
    entries: list[ActivityEntry] = Field(default_factory=list)


class Correction(BaseModel):
    correction_id: str
    target: str = Field(description="case, event, tracklet or identity id")
    field: str
    old: Any = None
    new: Any = None
    operator: str = "operator"
    ts: float
    note: str = ""


def utc_ts(dt: datetime) -> float:
    return dt.timestamp()
