"""The shared spine handed to every module and pipeline."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from parallax.core.bundle import BundleError, Registry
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
    # Sites served together share one sign in; this names the site whose cookie they all use.
    auth_scope: Optional[str] = None

    @classmethod
    def from_settings(cls, settings: Settings) -> "Context":
        from parallax.core.sitetime import set_site_timezone

        set_site_timezone(settings.timezone)
        s = settings.store
        ctx = cls(
            settings=settings,
            store=Store(s.url, s.evidence_dir, site_id=settings.site),
            log=EventLog(s.eventlog_path),
            registry=Registry(s.artifacts_dir),
        )
        if ctx.store.migrated:
            ctx.log.append("store_migrated_to_sites", "store", {"site_id": settings.site, "rows": ctx.store.migrated})
        return ctx

    @classmethod
    def load(cls, config_path: Optional[str | Path] = None) -> "Context":
        return cls.from_settings(load_settings(config_path))

    def bundle_dir(self, module: str, component: str) -> Optional[Path]:
        """The bundle a module should load, or None for its stand-in.

        A product build refuses any bundle not tagged ``product`` and says which one and why,
        instead of quietly falling back, because a research model inside a product is a licence
        breach, not a degraded mode.
        """
        selector = self.settings.modules.get(module, "production")
        path = self.registry.resolve(module, component, selector)
        if path is not None and self.settings.build == "product":
            tag = self.registry.licence_tag(module, component, path.name)
            if tag != "product":
                reason = f"its licence tag is {tag!r}" if tag else "it has no licence tag"
                self.log.append("bundle_refused", "context", {"module": module, "component": component,
                                                              "version": path.name, "tag": tag, "build": "product"})
                raise BundleError(
                    f"product build refused bundle {module}/{component} version {path.name}: {reason}. Promote a bundle "
                    "tagged product, set this module to a stand-in, or run the research build (--build research).")
        return path
