"""Platform configuration.

One YAML file describes a deployment (a site): its cameras, which perception backends to use,
the Re-ID and cascade thresholds, the reasoning model and where the store lives. Values can be
overridden with environment variables of the form ``PARALLAX__SECTION__KEY``.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Optional

import yaml
from pydantic import BaseModel, Field

from parallax.core.schemas import Camera


class PerceptionConfig(BaseModel):
    detector: str = Field(default="motion", description="rfdetr | motion")
    detector_threshold: float = 0.45
    rfdetr_size: str = "base"
    tracker: str = Field(default="bytetrack", description="bytetrack | iou")
    pose: str = Field(default="none", description="rtmpose | sidecar | none")
    sample_fps: float = 5.0
    min_person_height: int = 40
    track_lost_seconds: float = 1.5


class ReIDConfig(BaseModel):
    embedder: str = Field(default="auto", description="auto | bundle | histogram")
    adaptive_tau: float = Field(default=0.93, description="Keep a crop only if its similarity to every kept crop is below this")
    min_crops: int = 2
    max_crops: int = 12
    purity_split_threshold: float = 0.35
    camera_norm_lambda: float = 0.4
    tau_accept: float = 0.72
    tau_reject: float = 0.55
    margin_ambiguous: float = 0.04
    max_outfits: int = 4
    outfit_merge_sim: float = 0.88
    routing_half_life_hours: float = 12.0
    gait_min_walking_frames: int = 12
    gait_min_keypoint_conf: float = 0.35
    gait_weight_max: float = 0.7
    assignment_window_seconds: float = 4.0
    max_tracklet_seconds: float = Field(
        default=0.0,
        description=(
            "A stay in one camera longer than this is cut into chunks, so a person who sits in view still gets an id. "
            "0 turns chunking off. Chunks are decided on less evidence than a whole stay, which cost identity precision on the "
            "walking-only synthetic demo, so enable it per site where people stay in view for minutes"
        ),
    )
    provisional_merge_sim: float = 0.86
    live_label_interval_seconds: float = 1.0
    site_calibration: Optional[str] = Field(
        default=None, description="JSON written by 'parallax reid calibrate'; overrides bundle calibration for this site"
    )


class CascadeConfig(BaseModel):
    tier2_confident_harm: float = 0.80
    tier2_confident_normal: float = 0.25
    abandoned_seconds: float = 8.0
    abandoned_owner_distance: float = 2.5
    fall_aspect_ratio: float = 1.15
    fall_drop_fraction: float = 0.25
    protected_harms: list[str] = Field(default_factory=lambda: ["fall", "fight", "assault", "abandoned_object", "weapon"])


class AgentConfig(BaseModel):
    provider: str = Field(default="scripted", description="anthropic | openai_compatible | scripted | replay")
    model: str = "claude-haiku-4-5-20251001"
    base_url: Optional[str] = None
    api_key_env: str = "ANTHROPIC_API_KEY"
    fallback_provider: Optional[str] = Field(default="openai_compatible")
    fallback_model: Optional[str] = "qwen3:8b"
    fallback_base_url: Optional[str] = "http://localhost:11434/v1"
    vlm_base_url: Optional[str] = Field(default=None, description="OpenAI-compatible endpoint serving Qwen3-VL-2B")
    vlm_model: str = "Qwen/Qwen3-VL-2B-Instruct"
    max_rounds: int = 8
    max_seconds: float = 60.0
    max_cost_usd: float = 0.05
    input_cost_per_mtok: float = 1.0
    output_cost_per_mtok: float = 5.0


class ActivityConfig(BaseModel):
    window_seconds: float = 300.0


class StoreConfig(BaseModel):
    url: str = "sqlite:///runs/parallax.db"
    evidence_dir: str = "runs/evidence"
    eventlog_path: str = "runs/eventlog.jsonl"
    artifacts_dir: str = "artifacts"


class LiveConfig(BaseModel):
    realtime: bool = True
    speed: float = 1.0
    loop: bool = False
    stream_jpeg_quality: int = 70
    stream_max_width: int = 640


class Settings(BaseModel):
    site: str = "demo"
    cameras: list[Camera] = Field(default_factory=list)
    perception: PerceptionConfig = Field(default_factory=PerceptionConfig)
    reid: ReIDConfig = Field(default_factory=ReIDConfig)
    cascade: CascadeConfig = Field(default_factory=CascadeConfig)
    agent: AgentConfig = Field(default_factory=AgentConfig)
    activity: ActivityConfig = Field(default_factory=ActivityConfig)
    store: StoreConfig = Field(default_factory=StoreConfig)
    live: LiveConfig = Field(default_factory=LiveConfig)
    modules: dict[str, str] = Field(
        default_factory=lambda: {"reid": "production", "anomaly": "production", "search": "production"},
        description="Which registry version each module loads: production, latest, or an explicit version",
    )


def _apply_env_overrides(data: dict[str, Any]) -> dict[str, Any]:
    for key, value in os.environ.items():
        if not key.startswith("PARALLAX__"):
            continue
        parts = [p.lower() for p in key.split("__")[1:]]
        node = data
        for p in parts[:-1]:
            node = node.setdefault(p, {})
        node[parts[-1]] = yaml.safe_load(value)
    return data


def load_settings(path: Optional[str | Path] = None) -> Settings:
    data: dict[str, Any] = {}
    if path:
        p = Path(path)
        data = yaml.safe_load(p.read_text()) or {}
        base_dir = p.parent.parent if p.parent.name in {"sites", "configs"} else p.parent
        for cam in data.get("cameras", []):
            src = cam.get("source", "")
            if src and "://" not in src and not Path(src).is_absolute():
                candidate = (Path.cwd() / src)
                cam["source"] = str(candidate if candidate.exists() else (base_dir / src))
    data = _apply_env_overrides(data)
    return Settings(**data)
