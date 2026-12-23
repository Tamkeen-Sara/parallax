"""Alert rules: per site documents an administrator edits.

A rule names one of five kinds, a condition written as data (never code), a severity, a cooldown
and the recipients. The engine (``parallax.alerts.engine``) evaluates every rule of the site
against the signals the modules produce.

Kinds and their conditions:

* ``anomaly``: an event of Module 1 or the agent. ``event_kinds`` (empty for any), ``statuses``
  (default ``confirmed`` and ``abnormal``, the cascade's confident outcomes), ``min_score``, and
  ``use_event_severity`` (true: the alert takes the event's own severity, so a phone in class
  stays low while a confirmed fall is critical; otherwise the rule's severity).
* ``identity``: a watchlist match by Module 2. ``watchlist: true`` (anyone on the site's watchlist
  whose entry has not expired, ``parallax.alerts.watchlist``), ``identities`` (pseudonymous ids such as P17) or both,
  ``routes`` (the channels allowed to decide, such as ``face`` or ``appearance``; empty for any),
  ``min_score``. Only ``known`` verdicts match; an ambiguous or unknown verdict never alerts.
* ``movement``: what tracked people do inside a zone of one camera. ``type`` is ``zone_entry``,
  ``loitering`` (``dwell_s`` in the zone), ``wrong_way`` (moving against ``direction``, a vector in
  image coordinates, for at least ``min_travel_px``) or ``after_hours`` (anyone present outside
  ``hours``, ``[start, end]`` in footage local time, hours as decimals). ``camera_id`` and ``zone``
  (a polygon in pixels; empty means the whole frame).
* ``analytics``: a measured value crosses a threshold. ``metric`` (such as ``occupancy``),
  ``op`` (``>``, ``>=``, ``<``, ``<=``), ``threshold``, optional ``camera_id``.
* ``health``: the platform's own state. ``check`` is ``offline``, ``frozen`` (the picture has not
  changed for ``after_s``) or ``dropped_frames`` (share of frames dropped above ``max_drop_rate``).

Attire is a search attribute and an evaluation slice, never an alert rule: a rule whose condition
names any clothing attribute or garment is refused (``check_no_attire``).
"""

from __future__ import annotations

import re
import time
import uuid
from typing import Any, Literal, Optional

from pydantic import BaseModel, Field, ValidationError, field_validator, model_validator

from parallax.core.labels import ATTRIBUTES
from parallax.core.schemas import Severity

KINDS = ("anomaly", "identity", "movement", "analytics", "health")
MOVEMENT_TYPES = ("zone_entry", "loitering", "wrong_way", "after_hours")
HEALTH_CHECKS = ("offline", "frozen", "dropped_frames")
OPS = (">", ">=", "<", "<=")
SEVERITY_ORDER = {s.value: i for i, s in enumerate(Severity)}

# Words that make a condition about clothing: every clothing attribute of the label schema with
# its garment values (carried items are objects, not attire, and stay allowed), and common words.
_CLOTHING_ATTRIBUTES = [k for k in ATTRIBUTES if k != "carried_item"]
ATTIRE_TERMS = frozenset(
    {k.lower() for k in _CLOTHING_ATTRIBUTES}
    | {v.lower() for k in _CLOTHING_ATTRIBUTES for v in (ATTRIBUTES[k] or ()) if v not in ("none", "other", "open", "partial", "full")}
    | {"attire", "clothing", "clothes", "outfit", "garment", "dress", "veil", "niqab", "burqa", "face_covering",
       "head_covering", "headscarf", "colour", "color", "upper", "lower", "coverage"}
)


class RuleError(ValueError):
    """A rule that cannot be saved; the message says what to change."""


def _reason(e: ValidationError) -> str:
    """The validation errors as plain sentences an administrator can act on, each naming the field
    it concerns when there is one, without pydantic's type codes and links."""
    out = []
    for err in e.errors():
        msg = str(err.get("msg", "")).removeprefix("Value error, ")
        where = ".".join(str(x) for x in err.get("loc", ()))
        out.append(f"{where}: {msg}" if where else msg)
    return "; ".join(out)


def _words(value: Any) -> list[str]:
    """Every key and string inside a condition, split into lower case words (snake case kept whole
    and split, so ``head_covering`` matches both as one term and as its parts)."""
    out: list[str] = []
    if isinstance(value, dict):
        for k, v in value.items():
            out += _words(str(k)) + _words(v)
    elif isinstance(value, (list, tuple)):
        for v in value:
            out += _words(v)
    elif isinstance(value, str):
        low = value.lower()
        out += re.findall(r"[a-z0-9_]+", low) + re.findall(r"[a-z0-9]+", low)
    return out


def check_no_attire(condition: dict[str, Any]) -> None:
    hits = sorted({w for w in _words(condition) if w in ATTIRE_TERMS})
    if hits:
        raise RuleError(f"Alert rules may not use attire ({', '.join(hits)}). Attire is a search attribute and an "
                        "evaluation slice, never an alert rule.")


class Recipient(BaseModel):
    """Who receives an alert of this rule: an account (pseudonym) or everyone holding a role on the
    site, by the channels named, for alerts at or above ``min_severity``."""

    pseudonym: Optional[str] = None
    role: Optional[str] = None
    channels: list[Literal["web", "push"]] = Field(default_factory=lambda: ["web"])
    min_severity: Severity = Severity.info

    @model_validator(mode="after")
    def _one_target(self) -> "Recipient":
        if bool(self.pseudonym) == bool(self.role):
            raise ValueError("a recipient names either a pseudonym or a role")
        return self


class AlertRule(BaseModel):
    rule_id: str = Field(default_factory=lambda: "rule-" + uuid.uuid4().hex[:10])
    name: str
    kind: Literal["anomaly", "identity", "movement", "analytics", "health"]
    condition: dict[str, Any] = Field(default_factory=dict)
    severity: Severity = Severity.medium
    cooldown_s: float = Field(default=300.0, ge=0, description="Footage seconds before the same rule fires again for the same camera and subject")
    recipients: list[Recipient] = Field(default_factory=lambda: [Recipient(role="operator")])
    enabled: bool = True
    updated_by: str = "system"
    updated_at: float = Field(default_factory=time.time)

    @field_validator("condition")
    @classmethod
    def _condition(cls, v: dict[str, Any]) -> dict[str, Any]:
        check_no_attire(v)
        return v

    @model_validator(mode="after")
    def _check_kind(self) -> "AlertRule":
        # The name reaches recipients, so it follows the same rule as the condition.
        check_no_attire({"name": self.name})
        c = self.condition
        if self.kind == "movement":
            if c.get("type") not in MOVEMENT_TYPES:
                raise ValueError(f"a movement rule needs type, one of {MOVEMENT_TYPES}")
            if not c.get("camera_id"):
                raise ValueError("a movement rule needs camera_id")
            zone = c.get("zone") or []
            if zone and (len(zone) < 3 or any(len(p) != 2 for p in zone)):
                raise ValueError("zone is a polygon of at least three [x, y] points")
            if c["type"] == "loitering" and float(c.get("dwell_s", 0)) <= 0:
                raise ValueError("a loitering rule needs dwell_s above 0")
            if c["type"] == "wrong_way" and len(c.get("direction") or []) != 2:
                raise ValueError("a wrong_way rule needs direction as [dx, dy]")
            if c["type"] == "after_hours" and len(c.get("hours") or []) != 2:
                raise ValueError("an after_hours rule needs hours as [start, end]")
        elif self.kind == "identity":
            if not c.get("identities") and c.get("watchlist") is not True:
                raise ValueError("an identity rule needs watchlist: true or identities to watch")
        elif self.kind == "analytics":
            if not c.get("metric") or c.get("op") not in OPS or "threshold" not in c:
                raise ValueError(f"an analytics rule needs metric, op (one of {OPS}) and threshold")
        elif self.kind == "health":
            if c.get("check") not in HEALTH_CHECKS:
                raise ValueError(f"a health rule needs check, one of {HEALTH_CHECKS}")
        return self


def default_rules() -> list[AlertRule]:
    """The rules a site starts with: the cascade's confident anomalies (what alerted before rules
    existed), sightings of anyone on the watchlist, and the health of every camera. Administrators
    edit or add the rest."""
    return [
        AlertRule(rule_id="default-anomaly", name="Confirmed anomalies", kind="anomaly",
                  condition={"statuses": ["confirmed", "abnormal"], "use_event_severity": True}, severity=Severity.high, cooldown_s=0),
        AlertRule(rule_id="default-watchlist", name="Watchlist sightings", kind="identity", condition={"watchlist": True},
                  severity=Severity.high, cooldown_s=600),
        AlertRule(rule_id="default-offline", name="Camera offline", kind="health", condition={"check": "offline"},
                  severity=Severity.high, cooldown_s=600, recipients=[Recipient(role="site_admin")]),
        AlertRule(rule_id="default-frozen", name="Camera picture frozen", kind="health", condition={"check": "frozen", "after_s": 30},
                  severity=Severity.medium, cooldown_s=600, recipients=[Recipient(role="site_admin")]),
    ]


class RuleBook:
    """The rules of one site, kept in the store (kind ``alert_rule``). A site file may seed them
    (``alerts.rules``); after that the store is authoritative and edits are logged."""

    KIND = "alert_rule"

    def __init__(self, ctx: Any):
        self.ctx = ctx
        self._cache: Optional[list[AlertRule]] = None

    def seed(self, rules: Optional[list[dict[str, Any]]] = None) -> int:
        if self.ctx.store.count(self.KIND):
            return 0
        seeded = [AlertRule(**r) for r in rules] if rules else default_rules()
        for r in seeded:
            self._write(r)
        self.ctx.log.append("alert_rules_seeded", "alerts", {"rules": [r.rule_id for r in seeded]})
        return len(seeded)

    def _write(self, rule: AlertRule) -> None:
        self.ctx.store.put(self.KIND, rule.rule_id, rule.model_dump(mode="json"), status="enabled" if rule.enabled else "disabled",
                           ts=rule.updated_at)
        self._cache = None

    def all(self) -> list[AlertRule]:
        if self._cache is None:
            self._cache = sorted((AlertRule(**d) for d in self.ctx.store.query(self.KIND, limit=10_000)), key=lambda r: r.rule_id)
        return self._cache

    def enabled(self, kind: str) -> list[AlertRule]:
        return [r for r in self.all() if r.enabled and r.kind == kind]

    def get(self, rule_id: str) -> Optional[AlertRule]:
        return next((r for r in self.all() if r.rule_id == rule_id), None)

    def save(self, data: dict[str, Any], who: str) -> AlertRule:
        try:
            rule = AlertRule(**{**data, "updated_by": who, "updated_at": time.time()})
        except ValidationError as e:
            raise RuleError(_reason(e)) from e
        except ValueError as e:
            raise RuleError(str(e)) from e
        before = self.get(rule.rule_id)
        self._write(rule)
        self.ctx.log.append("alert_rule_saved", who, {"rule": rule.model_dump(mode="json"), "created": before is None})
        return rule

    def delete(self, rule_id: str, who: str) -> bool:
        if self.get(rule_id) is None:
            return False
        self.ctx.store.delete(self.KIND, rule_id)
        self._cache = None
        self.ctx.log.append("alert_rule_deleted", who, {"rule_id": rule_id})
        return True
