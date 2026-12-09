"""The site's clock: one time zone per site, the same on every machine.

Recording start times in site files and file names carry no time zone. They used to be read in the
time zone of whichever machine ran, so the same recording became Unix times five hours apart on a
Kaggle machine (UTC) and a laptop in Pakistan. Now every site declares ``timezone`` (an IANA name
such as ``Asia/Karachi``, or ``Etc/GMT+4`` for a fixed UTC-4), naive times are read in it when the
site file loads, and every timestamp is a true Unix time. Wall-clock readings (dates, hours, labels
on clips, after hours rules) are made in the same zone with ``local``.

A process holds one site at a time (``Context.from_settings`` sets the zone), which is how the server
and every command already work.
"""

from __future__ import annotations

from datetime import datetime, tzinfo
from typing import Optional
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

DEFAULT_TIMEZONE = "Asia/Karachi"

_zone: tzinfo = ZoneInfo(DEFAULT_TIMEZONE)
_name = DEFAULT_TIMEZONE


def zone_of(name: str) -> ZoneInfo:
    """The zone of an IANA name; raises ``ValueError`` for an unknown one."""
    try:
        return ZoneInfo(name)
    except (ZoneInfoNotFoundError, ValueError) as e:
        raise ValueError(f"unknown time zone '{name}'; use an IANA name such as Asia/Karachi or Etc/GMT+4") from e


def set_site_timezone(name: str) -> None:
    global _zone, _name
    _zone, _name = zone_of(name), name


def site_tz() -> tzinfo:
    return _zone


def site_timezone_name() -> str:
    return _name


def local(ts: float, tz: Optional[tzinfo] = None) -> datetime:
    """The wall-clock time of ``ts`` on the site's clock (aware)."""
    return datetime.fromtimestamp(float(ts), tz or _zone)


def aware(when: datetime, tz: Optional[tzinfo] = None) -> datetime:
    """``when`` with the site's zone attached when it has none."""
    return when if when.tzinfo is not None else when.replace(tzinfo=tz or _zone)


def to_ts(when: datetime, tz: Optional[tzinfo] = None) -> float:
    """Unix time of ``when``; a naive time is read on the site's clock."""
    return aware(when, tz).timestamp()
