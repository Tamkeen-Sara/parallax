"""Fail when a config or bundle manifest names a component that is not in docs/LICENCES.md.

Usage:
    python scripts/check_licences.py                       # configs plus artifacts/**/manifest.json
    python scripts/check_licences.py --bundles path/to/manifest.json ...

Exit code 0 means every component is registered, 1 means at least one is missing (each is listed
with the files that name it), and 2 means the register itself is malformed.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from parallax.core.licences import check_components, load_register  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--root", type=Path, default=ROOT)
    ap.add_argument("--register", type=Path, default=None)
    ap.add_argument("--bundles", type=Path, nargs="*", default=None,
                    help="bundle manifest files; default is every manifest.json under artifacts/")
    args = ap.parse_args(argv)
    register = args.register or args.root / "docs" / "LICENCES.md"
    try:
        entries = load_register(register)
    except (OSError, ValueError) as e:
        print(f"licence register problem: {e}", file=sys.stderr)
        return 2
    bundles = args.bundles if args.bundles is not None else sorted((args.root / "artifacts").rglob("manifest.json"))
    missing = check_components(args.root, register, bundles)
    unverified = sorted({e.name for e in entries.values() if not e.verified})
    print(f"{len({id(e) for e in entries.values()})} register entries, {len(unverified)} still unverified; "
          f"{len(bundles)} bundle manifests checked")
    if missing:
        print("Components named but missing from docs/LICENCES.md:")
        for name, where in missing.items():
            print(f"  {name}: named in {', '.join(where)}")
        return 1
    print("Every named component is in the register.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
