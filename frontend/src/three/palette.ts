// Scene colours for the three themes, taken from the 3D references (docs/mvp/reference/hero3d.html
// and seecs3d.html). Sage is the default: a deep sage ground, cream buildings and burgundy accents.
// This file imports nothing from three, so pages may read it without loading the 3D code.

import { useEffect, useState } from "react";
import type { Theme } from "../theme/tokens";

export interface ScenePalette {
  bg: string;
  ground: string;
  grid: string;
  bld: string;
  bldTop: string;
  edge: string;
  person: string;
  accent: string;
  alert: string;
  fog: string;
  text: string;
  chip: string;
  bloom: number;
  hemi: number;
  sun: number;
  /** Whether light adds up (dark themes glow) or mixes normally (Sage stays matte). */
  additive: boolean;
}

export const PALETTES: Record<Theme, ScenePalette> = {
  parchment: {
    bg: "#e9e1cf", ground: "#1c2420", grid: "#34403a", bld: "#f7f2e7", bldTop: "#ffffff", edge: "#7a2235",
    person: "#24211d", accent: "#9b2a42", alert: "#c8372d", fog: "#e3dac6", text: "#1f1c19", chip: "rgba(251,247,238,.95)",
    bloom: 0.2, hemi: 0.55, sun: 0.95, additive: false,
  },
  midnight: {
    bg: "#081022", ground: "#0e192e", grid: "#24314c", bld: "#1d2d4d", bldTop: "#2a3d63", edge: "#d4a65a",
    person: "#8fa3c4", accent: "#d4a65a", alert: "#ef8a7c", fog: "#070d19", text: "#ede6d6", chip: "rgba(10,18,34,.9)",
    bloom: 1.0, hemi: 0.75, sun: 0.7, additive: true,
  },
  ink: {
    bg: "#0d0b09", ground: "#17130f", grid: "#302921", bld: "#2a241e", bldTop: "#3a322a", edge: "#e07a3f",
    person: "#9a9386", accent: "#e07a3f", alert: "#f08f82", fog: "#0d0b09", text: "#f3ebdc", chip: "rgba(16,13,10,.92)",
    bloom: 0.9, hemi: 0.7, sun: 0.65, additive: true,
  },
};

function currentTheme(): Theme {
  const t = document.documentElement.dataset.theme;
  return t === "midnight" || t === "ink" ? t : "parchment";
}

/** The palette of the theme on <html>, following a change made on the profile or the public header. */
export function useScenePalette(): ScenePalette {
  const [theme, setTheme] = useState<Theme>(currentTheme);
  useEffect(() => {
    const obs = new MutationObserver(() => setTheme(currentTheme()));
    obs.observe(document.documentElement, { attributes: true, attributeFilter: ["data-theme"] });
    return () => obs.disconnect();
  }, []);
  return PALETTES[theme];
}

/** Whether the visitor asked for less motion; the scenes then hold still. */
export function useReducedMotion(): boolean {
  const query = "(prefers-reduced-motion: reduce)";
  const [reduce, setReduce] = useState(() => typeof matchMedia === "function" && matchMedia(query).matches);
  useEffect(() => {
    if (typeof matchMedia !== "function") return;
    const m = matchMedia(query);
    const on = () => setReduce(m.matches);
    m.addEventListener?.("change", on);
    return () => m.removeEventListener?.("change", on);
  }, []);
  return reduce;
}

/** Whether this browser can draw WebGL; without it the pages keep their flat layout. */
export function hasWebGL(): boolean {
  try {
    const c = document.createElement("canvas");
    return !!(c.getContext("webgl2") || c.getContext("webgl"));
  } catch {
    return false;
  }
}
