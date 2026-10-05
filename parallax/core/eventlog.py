"""Append-only, hash-chained event log.

Every record carries the SHA-256 hash of the record before it, so any later alteration,
deletion or reordering breaks the chain and is detected by ``verify``. The orchestrator writes
every prompt, response, tool call and model version here, which is what lets a verdict be
replayed exactly even after the external API model changes. Replay comes from the record,
not from model determinism.
"""

from __future__ import annotations

import hashlib
import json
import threading
import time
from pathlib import Path
from typing import Any, Iterator, Optional

GENESIS = "0" * 64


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
        with self._lock:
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
            with self.path.open("a", encoding="utf-8") as f:
                f.write(_canonical(rec) + "\n")
            self._head = h
            self._seq += 1
            return rec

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
