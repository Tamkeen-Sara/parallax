"""The hash-chained log stays one chain when several writers share a file.

On site A the server and a ``parallax bundle import`` command both appended to the same log. The
server chained onto the head it remembered from start up, so two records got the same sequence
number and parent, and every later replay failed its chain check. These tests hold that case.
"""

from __future__ import annotations

import multiprocessing as mp
from pathlib import Path

from parallax.core.eventlog import EventLog


def _write_many(path: str, actor: str, n: int) -> None:
    log = EventLog(path)
    for i in range(n):
        log.append("tick", actor, {"i": i})


def test_two_log_objects_on_one_file_keep_a_single_chain(tmp_path: Path) -> None:
    path = tmp_path / "eventlog.jsonl"
    server, command = EventLog(path), EventLog(path)
    server.append("started", "server", {})
    command.append("bundle_imported", "operator", {})
    server.append("llm_response", "orchestrator", {})
    check = EventLog(path).verify()
    assert check["ok"], check
    assert [r["seq"] for r in server.records()] == [0, 1, 2]


def test_two_processes_appending_at_once_keep_a_single_chain(tmp_path: Path) -> None:
    path = str(tmp_path / "eventlog.jsonl")
    ctx = mp.get_context("spawn")
    procs = [ctx.Process(target=_write_many, args=(path, f"writer{k}", 40)) for k in range(2)]
    for p in procs:
        p.start()
    for p in procs:
        p.join(60)
        assert p.exitcode == 0
    check = EventLog(path).verify()
    assert check["ok"], check
    assert check["records"] == 80


def test_a_tampered_record_is_still_detected(tmp_path: Path) -> None:
    path = tmp_path / "eventlog.jsonl"
    log = EventLog(path)
    for i in range(3):
        log.append("tick", "t", {"i": i})
    lines = path.read_text(encoding="utf-8").splitlines()
    lines[1] = lines[1].replace('"i":1', '"i":9')
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    check = EventLog(path).verify()
    assert not check["ok"] and check["broken_at"] == 1


def test_archive_keeps_the_old_file_byte_for_byte_and_the_new_chain_names_it(tmp_path: Path) -> None:
    import hashlib

    path = tmp_path / "eventlog.jsonl"
    a, b = EventLog(path), EventLog(path)
    a.append("x", "t", {})
    # Write a fork the way the old code could, so the archived chain is broken.
    lines = path.read_text(encoding="utf-8").splitlines()
    path.write_text("\n".join(lines + lines) + "\n", encoding="utf-8")
    before = path.read_bytes()
    rec = b.archive("forked at record 0", stamp="T1")
    old = tmp_path / "eventlog.archived-T1.jsonl"
    assert old.read_bytes() == before
    p = rec["payload"]
    assert p["archived_sha256"] == hashlib.sha256(before).hexdigest()
    assert p["archived_verify"]["ok"] is False and p["archived_file"] == old.name
    a.append("after", "t", {})  # an older writer continues the new chain, not the archived one
    check = EventLog(path).verify()
    assert check["ok"] and check["records"] == 2
    assert [r["kind"] for r in EventLog(path).records()] == ["log_archived", "after"]


def test_a_case_closed_before_an_archive_is_found_and_trusted_only_before_the_break(tmp_path: Path) -> None:
    path = tmp_path / "eventlog.jsonl"
    log = EventLog(path)
    log.append("case_open", "orchestrator", {}, case_id="early")
    log.append("verdict", "orchestrator", {}, case_id="early")
    log.append("tick", "server", {})
    # A forked copy of the last record breaks the chain after the early case.
    lines = path.read_text(encoding="utf-8").splitlines()
    path.write_text("\n".join(lines + lines[-1:]) + "\n", encoding="utf-8")
    log = EventLog(path)
    log.append("case_open", "orchestrator", {}, case_id="late")
    log.archive("forked", stamp="T1")
    log.append("tick", "t", {})
    early, late = log.case_records("early"), log.case_records("late")
    assert len(early["records"]) == 2 and early["chain_ok"] is True
    assert early["source"].endswith("eventlog.archived-T1.jsonl")
    assert len(late["records"]) == 1 and late["chain_ok"] is False
    assert log.case_records("never")["records"] == []


def test_an_archived_log_whose_bytes_changed_vouches_for_nothing(tmp_path: Path) -> None:
    path = tmp_path / "eventlog.jsonl"
    log = EventLog(path)
    log.append("case_open", "orchestrator", {}, case_id="c")
    log.archive("rotated", stamp="T1")
    old = tmp_path / "eventlog.archived-T1.jsonl"
    old.write_text(old.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    assert log.case_records("c")["chain_ok"] is False
