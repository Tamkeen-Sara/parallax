"""Fail the build when a theme colour pair is too low in contrast.

Reads ``frontend/src/theme/themes.css``, the only place colour values are written, and checks
every theme with the WCAG 2 contrast ratio:

* text pairs at least 4.5 to 1: ``text`` and ``text-muted`` on ``surface``, ``surface-raised``
  and ``surface-sunk``; ``accent`` on ``surface`` and ``surface-raised`` (accent is used for links);
  ``accent-text`` on ``accent`` (labels on primary buttons);
* severity and status colours at least 3 to 1 against ``surface`` and ``surface-raised``
  (they are always shown beside a word or shape, never alone);
* ``focus`` at least 3 to 1 against both surfaces, so the focus ring is visible.

Exit code 0 when every pair passes, 1 otherwise, 2 when the file cannot be read.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
THEMES = ROOT / "frontend" / "src" / "theme" / "themes.css"

TEXT_PAIRS = [(fg, bg) for fg in ("text", "text-muted") for bg in ("surface", "surface-raised", "surface-sunk")] + \
    [("accent", "surface"), ("accent", "surface-raised"), ("accent-text", "accent")]
GRAPHIC = ["severity-low", "severity-medium", "severity-high", "status-ok", "status-warn", "status-error", "focus"]


def parse_themes(css: str) -> dict[str, dict[str, str]]:
    themes: dict[str, dict[str, str]] = {}
    for selector, body in re.findall(r"([^{}]+)\{([^{}]*)\}", re.sub(r"/\*.*?\*/", "", css, flags=re.S)):
        names = re.findall(r'data-theme="([a-z]+)"', selector)
        tokens = dict(re.findall(r"--([a-z0-9-]+)\s*:\s*(#[0-9a-fA-F]{6})\s*;", body))
        for name in names:
            themes.setdefault(name, {}).update(tokens)
    return themes


def luminance(hex_colour: str) -> float:
    rgb = [int(hex_colour[i:i + 2], 16) / 255 for i in (1, 3, 5)]
    lin = [c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in rgb]
    return 0.2126 * lin[0] + 0.7152 * lin[1] + 0.0722 * lin[2]


def ratio(a: str, b: str) -> float:
    la, lb = sorted((luminance(a), luminance(b)), reverse=True)
    return (la + 0.05) / (lb + 0.05)


def check(themes: dict[str, dict[str, str]]) -> list[str]:
    failures = []
    for name, t in sorted(themes.items()):
        for fg, bg in TEXT_PAIRS:
            r = ratio(t[fg], t[bg])
            if r < 4.5:
                failures.append(f"{name}: {fg} {t[fg]} on {bg} {t[bg]} is {r:.2f} to 1, below 4.5")
        for fg in GRAPHIC:
            for bg in ("surface", "surface-raised"):
                r = ratio(t[fg], t[bg])
                if r < 3.0:
                    failures.append(f"{name}: {fg} {t[fg]} on {bg} {t[bg]} is {r:.2f} to 1, below 3")
    return failures


def main() -> int:
    try:
        themes = parse_themes(THEMES.read_text(encoding="utf-8"))
    except OSError as e:
        print(f"cannot read {THEMES}: {e}", file=sys.stderr)
        return 2
    missing = [n for n in ("parchment", "midnight", "ink") if n not in themes]
    if missing:
        print(f"themes missing from {THEMES.name}: {missing}", file=sys.stderr)
        return 1
    failures = check(themes)
    for f in failures:
        print(f)
    worst = {n: min(ratio(t[fg], t[bg]) for fg, bg in TEXT_PAIRS) for n, t in themes.items()}
    print(f"{len(themes)} themes checked; lowest text contrast: " + ", ".join(f"{n} {w:.2f}" for n, w in sorted(worst.items())))
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
