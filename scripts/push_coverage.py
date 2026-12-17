"""Publish a coverage.xml report to the Pushgateway, so the Model quality dashboard can show
the project's real, measured test coverage beside its evaluation suites.

The real work lives in ``parallax.pipelines.evaluation.pushgateway.push_coverage``, which reads
the XML's own line-rate and line counts and pushes them unchanged, the same way
``scripts/eval_publish.py`` pushes a saved evaluation report.

Usage: python scripts/push_coverage.py <coverage.xml> <gateway> [commit]
Example: python scripts/push_coverage.py coverage.xml localhost:9091 f8d04f8
"""
import subprocess
import sys
from pathlib import Path

from parallax.pipelines.evaluation.pushgateway import push_coverage


def _git_commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True).strip()
    except Exception:
        return "unknown"


def main(argv: list[str]) -> int:
    if len(argv) < 3:
        print(__doc__)
        return 2
    xml_path, gateway = Path(argv[1]), argv[2]
    commit = argv[3] if len(argv) > 3 else _git_commit()
    if not xml_path.exists():
        print(f"no coverage report at {xml_path}; run pytest --cov=parallax --cov-report=xml first")
        return 1
    push_coverage(xml_path, gateway, commit=commit)
    print(f"pushed coverage from {xml_path} (commit {commit}) to {gateway}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
