"""The Kaggle job queue retries a push that Kaggle refused for lack of a GPU session."""

from __future__ import annotations

import sys

from scripts.kaggle_queue import run_job


def test_a_refused_push_with_exit_code_zero_is_retried_until_accepted(tmp_path):
    flag = tmp_path / "refused_once"
    # Like the Kaggle CLI: the first call prints the refusal and still exits with 0.
    script = tmp_path / "push.py"
    script.write_text(
        "import pathlib, sys\n"
        f"f = pathlib.Path(r'{flag}')\n"
        "if not f.exists():\n"
        "    f.write_text('x'); print('Kernel push error: Maximum batch GPU session count of 2 reached.')\n"
        "else:\n"
        "    print('Kernel version 1 successfully pushed.')\n"
    )
    log = tmp_path / "q.log"
    code = run_job(f'"{sys.executable}" "{script}"', str(log), retry_seconds=0.0)
    text = log.read_text()
    assert code == 0 and text.count("=== attempt") == 2 and "successfully pushed" in text
