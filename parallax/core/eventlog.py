"""Append-only, hash-chained event log.

Every record carries the SHA-256 hash of the record before it, so any later alteration,
deletion or reordering breaks the chain and is detected by ``verify``. The orchestrator writes
every prompt, response, tool call and model version here, which is what lets a verdict be
replayed exactly even after the external API model changes. Replay comes from the record,
not from model determinism.

Several processes may write to one site's log: the server, an evaluation run and a command such
as ``parallax bundle import``. Each append therefore takes an operating system lock on the file and
chains onto the last record actually in the file, never onto a head remembered in memory, so a
second writer cannot fork the chain. The lock is held on a small sidecar file (``<log>.lock``),
because a lock on Windows blocks reads of the locked bytes and readers must never wait.
"""

from __future__ import annotations

import hashlib
import json
import os
import threading
import time
from pathlib import Path
from typing import Any, Iterator, Optional

GENESIS = "0" * 64

if os.name == "nt":
    import msvcrt

    def _lock(f) -> None:
        f.seek(0)
        while True:
            try:
                msvcrt.locking(f.fileno(), msvcrt.LK_LOCK, 1)
                return
            except OSError:  # LK_LOCK gives up after ten seconds; keep waiting for the other writer
                continue

    def _unlock(f) -> None:
        f.seek(0)
        msvcrt.locking(f.fileno(), msvcrt.LK_UNLCK, 1)
else:
    import fcntl

    def _lock(f) -> None:
        fcntl.flock(f.fileno(), fcntl.LOCK_EX)

    def _unlock(f) -> None:
        fcntl.flock(f.fileno(), fcntl.LOCK_UN)


def _last_record(f) -> Optional[dict[str, Any]]:
    """The last complete record of an open log file, read backwards from its end."""
    f.seek(0, os.SEEK_END)
    end = f.tell()
    buf = b""
    pos = end
    while pos > 0:
        step = min(65536, pos)
        pos -= step
        f.seek(pos)
        buf = f.read(step) + buf
        lines = [ln for ln in buf.split(b"\n") if ln.strip()]
        if len(lines) >= 2 or (pos == 0 and lines):
            return json.loads(lines[-1])
    return None


def _canonical(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), default=str)


def record_hash(prev_hash: str, body: dict[str, Any]) -> str:
    return hashlib.sha256((prev_hash + _canonical(body)).encode("utf-8")).hexdigest()


class EventLog:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._head = GENESIS
        self._seq = 0
        if self.path.exists():
            for rec in self._read_raw():
                self._head = rec["hash"]
                self._seq = rec["seq"] + 1

    @property
    def head(self) -> str:
        return self._head

    def append(self, kind: str, actor: str, payload: dict[str, Any], case_id: Optional[str] = None) -> dict[str, Any]:
        lock_path = self.path.with_name(self.path.name + ".lock")
        with self._lock, lock_path.open("a+b") as lf, self.path.open("a+b") as f:
            _lock(lf)
            try:
                last = _last_record(f)
                if last is not None:
                    self._head, self._seq = last["hash"], last["seq"] + 1
                body = {
                    "seq": self._seq,
                    "ts": time.time(),
                    "kind": kind,
                    "actor": actor,
                    "case_id": case_id,
                    "payload": payload,
                    "prev": self._head,
                }
                h = record_hash(self._head, body)
                rec = {**body, "hash": h}
                f.seek(0, os.SEEK_END)
                f.write((_canonical(rec) + "\n").encode("utf-8"))
                f.flush()
                self._head = h
                self._seq += 1
                return rec
            finally:
                _unlock(lf)

    def _read_raw(self) -> Iterator[dict[str, Any]]:
        if not self.path.exists():
            return
        with self.path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    yield json.loads(line)

    def records(self, case_id: Optional[str] = None, kind: Optional[str] = None) -> list[dict[str, Any]]:
        out = []
        for rec in self._read_raw():
            if case_id is not None and rec.get("case_id") != case_id:
                continue
            if kind is not None and rec.get("kind") != kind:
                continue
            out.append(rec)
        return out

    def verify(self) -> dict[str, Any]:
        """Recompute the chain. Returns ok, number of records and the first broken sequence number."""
        prev = GENESIS
        n = 0
        for rec in self._read_raw():
            body = {k: v for k, v in rec.items() if k != "hash"}
            if body.get("prev") != prev:
                return {"ok": False, "records": n, "broken_at": rec.get("seq"), "reason": "prev pointer mismatch"}
            if record_hash(prev, body) != rec["hash"]:
                return {"ok": False, "records": n, "broken_at": rec.get("seq"), "reason": "hash mismatch"}
            prev = rec["hash"]
            n += 1
        return {"ok": True, "records": n, "broken_at": None, "head": prev}
