"""The web app's design rules: colours only in the theme file, and every theme passes contrast."""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "frontend" / "src"
THEMES = SRC / "theme" / "themes.css"
COLOUR = re.compile(r"#[0-9a-fA-F]{3,8}\b|\brgba?\(|\bhsla?\(")


def test_no_component_names_a_colour():
    hits = []
    for p in list(SRC.rglob("*.css")) + list(SRC.rglob("*.tsx")) + list(SRC.rglob("*.ts")):
        if p == THEMES or p.name.endswith(".test.tsx"):
            continue
        for n, line in enumerate(p.read_text(encoding="utf-8").splitlines(), 1):
            code = line.split("//")[0]
            for m in COLOUR.finditer(code):
                # Allow hex-looking ids such as anchors, never colour properties.
                hits.append(f"{p.relative_to(ROOT)}:{n}: {m.group(0)}")
    assert not hits, "colours belong in frontend/src/theme/themes.css:\n" + "\n".join(hits[:30])


def test_every_theme_passes_the_contrast_check():
    res = subprocess.run([sys.executable, str(ROOT / "scripts" / "check_contrast.py")], capture_output=True, text=True)
    assert res.returncode == 0, res.stdout + res.stderr


def test_three_themes_and_semantic_tokens_exist():
    css = THEMES.read_text(encoding="utf-8")
    for theme in ("parchment", "midnight", "ink"):
        assert f'data-theme="{theme}"' in css
    for token in ("surface", "surface-raised", "rule", "text", "text-muted", "accent", "accent-text", "focus",
                  "severity-low", "severity-medium", "severity-high", "status-ok", "status-warn", "status-error"):
        assert css.count(f"--{token}:") == 3, token
