"""Write a random scrape token for Prometheus to runs/monitoring/metrics_token (git ignored).

The server reads the same file when PARALLAX_METRICS_TOKEN_FILE names it, so Prometheus can scrape
/metrics without a user account. Running it again keeps an existing token unless --new is given.

    python scripts/monitoring_token.py
"""

from __future__ import annotations

import secrets
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main(argv: list[str]) -> int:
    path = ROOT / "runs" / "monitoring" / "metrics_token"
    if path.exists() and "--new" not in argv:
        print(f"kept the existing token in {path}")
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(secrets.token_urlsafe(32) + "\n", encoding="utf-8")
        print(f"wrote a new token to {path}")
    print(f"Start the server with PARALLAX_METRICS_TOKEN_FILE={path.relative_to(ROOT).as_posix()} so it accepts the token.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
