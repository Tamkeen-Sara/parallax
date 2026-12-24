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

    def archive(self, reason: str, stamp: Optional[str] = None) -> dict[str, Any]:
        """Close this log and start a new chain that names it, without changing a byte of the old file.

        The old file is renamed to ``<stem>.archived-<stamp>.jsonl`` next to the log. The new log
        opens with one ``log_archived`` record holding the archived file's name, its last hash, its
        record count and the result of verifying it, so the new chain vouches for exactly which
        file came before it, broken or not. Used when a chain is already broken and cannot be
        repaired, since an append only log is never rewritten.
        """
        stamp = stamp or time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
        lock_path = self.path.with_name(self.path.name + ".lock")
        with self._lock, lock_path.open("a+b") as lf:
            _lock(lf)
            try:
                if not self.path.exists():
                    raise FileNotFoundError(f"no event log at {self.path}")
                check = self.verify()
                with self.path.open("rb") as f:
                    last = _last_record(f)
                target = self.path.with_name(f"{self.path.stem}.archived-{stamp}{self.path.suffix}")
                if target.exists():
                    raise FileExistsError(f"{target} already exists")
                digest = hashlib.sha256(self.path.read_bytes()).hexdigest()
                self.path.rename(target)
                self._head, self._seq = GENESIS, 0
            finally:
                _unlock(lf)
        payload = {
            "archived_file": target.name,
            "archived_sha256": digest,
            "archived_last_hash": last["hash"] if last else None,
            "archived_last_seq": last["seq"] if last else None,
            "archived_verify": check,
            "reason": reason,
        }
        return self.append("log_archived", "operator", payload)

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
        if case_id is not None:
            # A record of this case contains its id, so the other lines are skipped before they are
            # parsed: on a long log that is most of the time a case page spends waiting.
            if not self.path.exists():
                return out
            with self.path.open("r", encoding="utf-8") as f:
                for line in f:
                    if case_id not in line:
                        continue
                    rec = json.loads(line)
                    if rec.get("case_id") == case_id and (kind is None or rec.get("kind") == kind):
                        out.append(rec)
            return out
        for rec in self._read_raw():
            if case_id is not None and rec.get("case_id") != case_id:
                continue
            if kind is not None and rec.get("kind") != kind:
                continue
            out.append(rec)
        return out

    def archived(self) -> list[dict[str, Any]]:
        """The archived logs this log descends from, newest first, each with how far it can be trusted.

        Each entry gives the archived file, whether its bytes still match the digest the next chain
        vouched for, and its own verification. A record of an archived log is intact when the file
        matches and the record comes before the point where its chain broke, if it broke.
        """
        out: list[dict[str, Any]] = []
        log: Optional[EventLog] = self
        while log is not None:
            first = next(log._read_raw(), None)
            if not first or first.get("kind") != "log_archived":
                break
            p = first["payload"]
            path = log.path.with_name(p["archived_file"])
            if not path.exists():
                out.append({"path": str(path), "exists": False, "matches_digest": False, "verify": None})
                break
            matches = hashlib.sha256(path.read_bytes()).hexdigest() == p.get("archived_sha256")
            prior = EventLog.__new__(EventLog)
            prior.path, prior._lock, prior._head, prior._seq = path, threading.Lock(), GENESIS, 0
            out.append({"path": str(path), "exists": True, "matches_digest": matches, "verify": prior.verify(), "log": prior})
            log = prior
        return out

    def case_records(self, case_id: str) -> dict[str, Any]:
        """A case's records from this log or, if it was closed before an archive, from the archived log.

        Returns the records, where they were found and whether that part of the chain is intact.
        """
        recs = self.records(case_id=case_id)
        if recs:
            return {"records": recs, "source": str(self.path), "chain_ok": self.verify()["ok"]}
        for seg in self.archived():
            if not seg["exists"]:
                return {"records": [], "source": seg["path"], "chain_ok": False}
            recs = seg["log"].records(case_id=case_id)
            if recs:
                broken = seg["verify"]["broken_at"]
                intact = seg["matches_digest"] and (broken is None or max(r["seq"] for r in recs) < broken)
                return {"records": recs, "source": seg["path"], "chain_ok": bool(intact)}
        return {"records": [], "source": None, "chain_ok": self.verify()["ok"]}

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
