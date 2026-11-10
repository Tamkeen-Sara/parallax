// Design tokens. The values live only in themes.css; this file names the tokens and the themes,
// so components and code can refer to a token without ever naming a colour.

export const THEMES = ["parchment", "midnight", "ink"] as const;
export type Theme = (typeof THEMES)[number];
export const DEFAULT_THEME: Theme = "parchment";

export const THEME_LABELS: Record<Theme, string> = {
  parchment: "Parchment (day)",
  midnight: "Midnight (night)",
  ink: "Ink (presentation)",
};

// Semantic tokens from the implementation plan, section 7. Each is a CSS custom property.
export const TOKENS = [
  "surface",
  "surface-raised",
  "surface-sunk",
  "rule",
  "rule-strong",
  "text",
  "text-muted",
  "accent",
  "accent-text",
  "secondary",
  "focus",
  "severity-low",
  "severity-medium",
  "severity-high",
  "status-ok",
  "status-warn",
  "status-error",
] as const;
export type Token = (typeof TOKENS)[number];

export const token = (name: Token): string => `var(--${name})`;

export const SPACE = [4, 8, 12, 16, 24, 32] as const;
export const TYPE_SCALE = [12, 13, 15, 18, 22, 28] as const;

const STORAGE_KEY = "parallax-theme";

export function storedTheme(): Theme {
  try {
    const t = localStorage.getItem(STORAGE_KEY);
    return (THEMES as readonly string[]).includes(t ?? "") ? (t as Theme) : DEFAULT_THEME;
  } catch {
    // Storage can be blocked; fall back to the default theme.
    return DEFAULT_THEME;
  }
}

export function applyTheme(theme: Theme): void {
  document.documentElement.dataset.theme = theme;
  try {
    localStorage.setItem(STORAGE_KEY, theme);
  } catch {
    // The theme still applies for this visit when storage is blocked.
  }
}
