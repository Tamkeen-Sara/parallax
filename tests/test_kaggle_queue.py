"""The Kaggle job queue retries a push that Kaggle refused for lack of a GPU session, or that a dropped connection stopped."""

from __future__ import annotations

import sys

from scripts.kaggle_queue import run_job

NL = "\n"


def _script(tmp_path, name: str, lines: list[str]):
    p = tmp_path / name
    p.write_text(NL.join(lines) + NL)
    return p


def test_a_refused_push_with_exit_code_zero_is_retried_until_accepted(tmp_path):
    flag = tmp_path / "refused_once"
    # Like the Kaggle CLI: the first call prints the refusal and still exits with 0.
    script = _script(tmp_path, "push.py", [
        "import pathlib",
        f"f = pathlib.Path(r'{flag}')",
        "if not f.exists():",
        "    f.write_text('x'); print('Kernel push error: Maximum batch GPU session count of 2 reached.')",
        "else:",
        "    print('Kernel version 1 successfully pushed.')",
    ])
    log = tmp_path / "q.log"
    code = run_job(f'"{sys.executable}" "{script}"', str(log), retry_seconds=0.0)
    text = log.read_text()
    assert code == 0 and text.count("=== attempt") == 2 and "successfully pushed" in text


def test_a_network_failure_is_retried_but_a_real_error_is_not(tmp_path):
    flag = tmp_path / "failed_once"
    script = _script(tmp_path, "push.py", [
        "import pathlib, sys",
        f"f = pathlib.Path(r'{flag}')",
        "if not f.exists():",
        "    f.write_text('x'); print('socket.gaierror: [Errno 11001] getaddrinfo failed'); sys.exit(1)",
        "print('pushed')",
    ])
    log = tmp_path / "q.log"
    assert run_job(f'"{sys.executable}" "{script}"', str(log), retry_seconds=0.0) == 0
    assert log.read_text().count("=== attempt") == 2
    bad = _script(tmp_path, "bad.py", ["import sys", "print('KeyError: notebook')", "sys.exit(3)"])
    log2 = tmp_path / "q2.log"
    assert run_job(f'"{sys.executable}" "{bad}"', str(log2), retry_seconds=0.0) == 3
    assert log2.read_text().count("=== attempt") == 1
