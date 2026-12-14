"""Strict real-models mode (plan task 2.14).

A stand-in model keeps the platform runnable before the real one exists, but it must never run
silently. Every stand-in the current settings would use is listed here with the way to replace it.
On any site other than the synthetic demo the run stops when a stand-in is not allowed by name;
when it is allowed, the name is reported with every output and by the health endpoint.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Optional

from parallax.core.config import Settings


class StrictModelsError(RuntimeError):
    """Raised at start up when a stand-in would run and the site did not allow it."""


@dataclass(frozen=True)
class StandIn:
    key: str
    what: str
    fix: str

    def to_dict(self) -> dict[str, str]:
        return asdict(self)


def strict_enabled(settings: Settings) -> bool:
    """On by default for every site except the synthetic demo; a site file can set it either way."""
    if settings.strict_models is not None:
        return bool(settings.strict_models)
    return not settings.site.startswith("demo")


def find_standins(settings: Settings, ctx: Optional[Any] = None) -> list[StandIn]:
    """The stand-ins these settings would run. ``ctx`` lets the check see which bundles are registered."""
    found: list[StandIn] = []
    det = settings.perception.detector
    if det == "motion":
        found.append(StandIn("detector:motion", "Motion detection (background subtraction) instead of a person detector",
                             "set perception.detector to rfdetr (GPU or CPU) or yolox"))
    elif det == "sidecar":
        found.append(StandIn("detector:sidecar", "Ground truth boxes from the dataset instead of a detector",
                             "set perception.detector to rfdetr, or allow detector:sidecar for a ground truth protocol run"))
    if settings.perception.pose == "sidecar":
        found.append(StandIn("pose:sidecar", "Ground truth keypoints instead of a pose model", "set perception.pose to rtmpose"))
    cache = settings.perception.cache
    if ctx is not None:
        if settings.reid.embedder == "histogram" and not cache:
            found.append(StandIn("appearance:histogram", "Colour histogram appearance instead of the CLIP-ReID bundle",
                                 "promote a reid/appearance bundle and set reid.embedder to bundle"))
        elif settings.reid.embedder == "auto" and not cache and ctx.bundle_dir("reid", "appearance") is None:
            found.append(StandIn("appearance:histogram", "Colour histogram appearance, no reid/appearance bundle is registered",
                                 "run parallax bundle import <zip> --promote with the appearance bundle"))
        if ctx.bundle_dir("reid", "gait") is None:
            found.append(StandIn("gait:heuristic", "Body proportion heuristic instead of SkeletonGait",
                                 "promote a reid/gait bundle, or allow gait:heuristic while pose is off"))
        if ctx.bundle_dir("anomaly", "fall") is None:
            found.append(StandIn("fall:rule", "A persistence rule on pose instead of the trained fall model",
                                 "run parallax bundle import <zip> --promote with the anomaly/fall bundle"))
        if ctx.bundle_dir("search", "text_image") is None:
            found.append(StandIn("search:colour", "Colour attributes from a foreground mask instead of the text to image model",
                                 "run parallax bundle import <zip> --promote with the search/text_image bundle"))
    if settings.store.url.startswith("sqlite"):
        found.append(StandIn("store:sqlite", "SQLite, the development database, instead of PostgreSQL with pgvector",
                             "start PostgreSQL (docker compose --profile postgres up -d) and set store.url to postgresql://..."))
    if settings.agent.provider == "scripted":
        found.append(StandIn("agent:scripted", "The scripted planner instead of a reasoning model",
                             "set agent.provider to openai_compatible and serve a local Qwen3 model"))
    return found


def check_models(settings: Settings, ctx: Optional[Any] = None) -> list[StandIn]:
    """Return the stand-ins that are allowed. Raise StrictModelsError for any that are not."""
    found = find_standins(settings, ctx)
    allowed = set(settings.allow_standins)
    if strict_enabled(settings):
        refused = [s for s in found if s.key not in allowed]
        if refused:
            lines = "; ".join(f"{s.key}: {s.what}. To fix, {s.fix}" for s in refused)
            raise StrictModelsError(
                f"Strict models mode is on for site {settings.site!r} and {len(refused)} stand-in(s) would run: {lines}. "
                "Name a stand-in under allow_standins in the site file only if it is intended, or set strict_models: false."
            )
    return found
