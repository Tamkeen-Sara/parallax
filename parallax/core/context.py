"""The shared spine handed to every module and pipeline."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from parallax.core.bundle import Registry
from parallax.core.bus import Bus
from parallax.core.config import Settings, load_settings
from parallax.core.eventlog import EventLog
from parallax.core.store import Store


@dataclass
class Context:
    settings: Settings
    store: Store
    log: EventLog
    registry: Registry
    bus: Bus = field(default_factory=Bus)

    @classmethod
    def from_settings(cls, settings: Settings) -> "Context":
        s = settings.store
        return cls(
            settings=settings,
            store=Store(s.url, s.evidence_dir),
            log=EventLog(s.eventlog_path),
            registry=Registry(s.artifacts_dir),
        )

    @classmethod
    def load(cls, config_path: Optional[str | Path] = None) -> "Context":
        return cls.from_settings(load_settings(config_path))

    def bundle_dir(self, module: str, component: str) -> Optional[Path]:
        selector = self.settings.modules.get(module, "production")
        return self.registry.resolve(module, component, selector)
