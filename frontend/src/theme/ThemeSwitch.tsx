import { useEffect, useState } from "react";
import { THEMES, THEME_LABELS, applyTheme, storedTheme, type Theme } from "./tokens";

// Two swatches per mode, its base colour and its accent, from the swatch tokens in themes.css.
// They picture each mode, so they stay the same whichever mode is on.
const SWATCH: Record<Theme, [string, string]> = {
  parchment: ["var(--swatch-sage-base)", "var(--swatch-sage-accent)"],
  midnight: ["var(--swatch-midnight-base)", "var(--swatch-midnight-accent)"],
  ink: ["var(--swatch-ink-base)", "var(--swatch-ink-accent)"],
};

// Shown in this order on screen: Ink, Sage, Midnight.
const ORDER: Theme[] = ["ink", "parchment", "midnight"];

// The colour mode switch, used in the console top bar and the public header. The choice is kept
// per browser and followed by every open tab, so the site changes mode in one place.
export function ThemeSwitch({ className = "" }: { className?: string }) {
  const [theme, setTheme] = useState<Theme>(storedTheme);
  useEffect(() => applyTheme(theme), [theme]);
  useEffect(() => {
    const onStorage = (e: StorageEvent) => {
      if (e.key === "parallax-theme" && (THEMES as readonly string[]).includes(e.newValue ?? "")) setTheme(e.newValue as Theme);
    };
    window.addEventListener("storage", onStorage);
    return () => window.removeEventListener("storage", onStorage);
  }, []);
  return (
    <div className={`mode-switch ${className}`} role="group" aria-label="Theme">
      <span className="topbar-label mode-switch-label">Theme</span>
      <div className="mode-switch-track">
        {ORDER.map((t) => (
          <button key={t} type="button" className={`mode-btn${t === theme ? " on" : ""}`} aria-pressed={t === theme} onClick={() => setTheme(t)}>
            <span className="mode-sw" aria-hidden="true" style={{ background: SWATCH[t][0], boxShadow: `3px 0 0 0 ${SWATCH[t][1]}` }} />
            {THEME_LABELS[t]}
          </button>
        ))}
      </div>
    </div>
  );
}
