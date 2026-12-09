"""The watchlist: pseudonymous identities an operator has asked to be alerted about (Phase A P1).

An entry names one identity (such as P17), why it is watched and until when. Entries live in the
store (kind ``watchlist_entry``, one per identity) and every addition, change and removal is
written to the event log with who made it, so the audit log can answer who watched whom and why.

An entry holds no picture. Enrolling "from a photo" means the operator used photo search to find
the identity first; only the identity id is kept. The reason follows the same attire rule as alert
rules, since it reaches whoever receives the alert: attire is never a reason to watch someone.

Expiry is wall clock time, because it is an administrative decision about the present and not a
moment in the footage. An expired entry stays listed, marked expired, until someone removes or
renews it, and it no longer matches. Identity rules use the watchlist through the condition
``{"watchlist": true}`` (see ``parallax.alerts.rules``).
"""

from __future__ import annotations

import time
from typing import Any, Literal, Optional

from pydantic import BaseModel, Field, field_validator

from parallax.alerts.rules import RuleError, check_no_attire

DAY_S = 86_400.0


class WatchlistError(ValueError):
    """An entry that cannot be saved; the message says why."""


class WatchEntry(BaseModel):
    global_id: str
    reason: str = Field(min_length=3, max_length=500)
    expires_at: float = Field(description="Wall clock Unix time after which the entry no longer matches")
    via: Literal["identity", "photo"] = "identity"
    added_by: str = "operator"
    added_at: float = Field(default_factory=time.time)
    updated_by: str = "operator"
    updated_at: float = Field(default_factory=time.time)

    @field_validator("reason")
    @classmethod
    def _reason(cls, v: str) -> str:
        v = " ".join(v.split())
        try:
            check_no_attire({"reason": v})
        except RuleError as e:
            raise ValueError(str(e).replace("Alert rules may not", "A watchlist reason may not")) from e
        return v

    def active(self, now: Optional[float] = None) -> bool:
        return self.expires_at > (time.time() if now is None else now)


class Watchlist:
    KIND = "watchlist_entry"

    def __init__(self, ctx: Any):
        self.ctx = ctx

    @property
    def max_days(self) -> float:
        return float(self.ctx.settings.alerts.watchlist_max_days)

    def all(self) -> list[WatchEntry]:
        return sorted((WatchEntry(**d) for d in self.ctx.store.query(self.KIND, limit=10_000)), key=lambda e: e.added_at)

    def get(self, global_id: str) -> Optional[WatchEntry]:
        d = self.ctx.store.get(self.KIND, global_id)
        return WatchEntry(**d) if d else None

    def watched(self, global_id: Optional[str], now: Optional[float] = None) -> bool:
        """Whether an identity is on the watchlist and its entry has not expired."""
        e = self.get(global_id) if global_id else None
        return bool(e and e.active(now))

    def _check_expiry(self, expires_at: float, now: float) -> None:
        if expires_at <= now:
            raise WatchlistError("The expiry must be in the future.")
        if expires_at - now > self.max_days * DAY_S + 60:
            raise WatchlistError(f"An entry may last at most {self.max_days:g} days; renew it when it runs out.")

    def add(self, global_id: str, reason: str, expires_at: float, who: str, via: str = "identity") -> WatchEntry:
        if self.ctx.store.get("identity", global_id) is None:
            raise KeyError(global_id)
        if self.get(global_id) is not None:
            raise WatchlistError(f"{global_id} is already on the watchlist; change its entry instead.")
        now = time.time()
        self._check_expiry(expires_at, now)
        try:
            entry = WatchEntry(global_id=global_id, reason=reason, expires_at=expires_at, via=via, added_by=who, added_at=now,
                               updated_by=who, updated_at=now)
        except ValueError as e:
            raise WatchlistError(_first_error(e)) from e
        self._write(entry)
        self.ctx.log.append("watchlist_added", who, {"global_id": global_id, "reason": entry.reason, "expires_at": expires_at, "via": entry.via})
        return entry

    def update(self, global_id: str, who: str, reason: Optional[str] = None, expires_at: Optional[float] = None) -> WatchEntry:
        before = self.get(global_id)
        if before is None:
            raise KeyError(global_id)
        now = time.time()
        if expires_at is not None:
            self._check_expiry(expires_at, now)
        try:
            entry = WatchEntry(**{**before.model_dump(), "reason": before.reason if reason is None else reason,
                                  "expires_at": before.expires_at if expires_at is None else expires_at, "updated_by": who, "updated_at": now})
        except ValueError as e:
            raise WatchlistError(_first_error(e)) from e
        self._write(entry)
        changed = {k: {"from": getattr(before, k), "to": getattr(entry, k)} for k in ("reason", "expires_at") if getattr(before, k) != getattr(entry, k)}
        self.ctx.log.append("watchlist_changed", who, {"global_id": global_id, "changed": changed})
        return entry

    def remove(self, global_id: str, who: str, note: str = "") -> bool:
        if self.get(global_id) is None:
            return False
        self.ctx.store.delete(self.KIND, global_id)
        self.ctx.log.append("watchlist_removed", who, {"global_id": global_id, **({"note": note} if note else {})})
        return True

    def history(self, global_id: Optional[str] = None) -> list[dict[str, Any]]:
        """Every logged change to the watchlist, newest first, optionally for one identity."""
        kinds = ("watchlist_added", "watchlist_changed", "watchlist_removed")
        rows = [r for r in self.ctx.log.records() if r.get("kind") in kinds
                and (global_id is None or (r.get("payload") or {}).get("global_id") == global_id)]
        return rows[::-1]

    def _write(self, entry: WatchEntry) -> None:
        self.ctx.store.put(self.KIND, entry.global_id, entry.model_dump(mode="json"), global_id=entry.global_id, ts=entry.updated_at)


def _first_error(e: ValueError) -> str:
    """The first validation message, without pydantic's prefix, for showing to the operator."""
    errors = getattr(e, "errors", None)
    if callable(errors) and errors():
        return str(errors()[0].get("msg", e)).removeprefix("Value error, ")
    return str(e)
