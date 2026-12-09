"""Run Kaggle jobs one after another, each starting as soon as Kaggle accepts another GPU session.

The account allows two GPU sessions at a time. A push beyond that fails with "Maximum batch GPU
session count", so each job is retried every few minutes until Kaggle accepts it, then the queue
moves on. A job is any command line; its output goes to the log file given with it.

    python scripts/kaggle_queue.py runs/q1.log "python scripts/kaggle_perception_cache.py" runs/q2.log "parallax train run ..."
"""

from __future__ import annotations

import os
import shlex
import subprocess
import sys
import time

BUSY = "Maximum batch GPU session count"
# A dropped connection on this side is worth another try too, not the end of the queue.
NETWORK = ("getaddrinfo failed", "WinError 10060", "WinError 11001", "ConnectionError", "Max retries exceeded")


def run_job(cmd: str, log: str, retry_seconds: float = 180.0, max_hours: float = 8.0) -> int:
    env = {**os.environ, "PYTHONUTF8": "1", "PYTHONUNBUFFERED": "1"}
    start = time.time()
    attempt = 0
    while True:
        attempt += 1
        with open(log, "a", encoding="utf-8") as fh:
            fh.write(f"\n=== attempt {attempt} at {time.strftime('%H:%M:%S')}: {cmd}\n")
            fh.flush()
            # Windows-style splitting keeps quote characters inside a token, so they are removed here.
            args = [t[1:-1] if len(t) > 1 and t[0] == t[-1] == '"' else t for t in shlex.split(cmd, posix=False)]
            proc = subprocess.run(args, stdout=fh, stderr=subprocess.STDOUT, env=env)
        with open(log, encoding="utf-8", errors="replace") as fh:
            tail = fh.read()[-4000:]
        # The Kaggle CLI exits with 0 even when it refuses a push for lack of a GPU session, so the
        # refusal message, not the exit code, decides whether to wait and retry.
        last = tail.split("=== attempt")[-1]
        if BUSY not in last and not (proc.returncode != 0 and any(n in last for n in NETWORK)):
            return proc.returncode
        if time.time() - start > max_hours * 3600:
            return proc.returncode
        time.sleep(retry_seconds)


def main(argv: list[str]) -> int:
    if len(argv) % 2:
        print("usage: kaggle_queue.py LOG CMD [LOG CMD ...]", file=sys.stderr)
        return 2
    for log, cmd in zip(argv[0::2], argv[1::2]):
        code = run_job(cmd, log)
        print(f"{cmd} -> exit {code}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
