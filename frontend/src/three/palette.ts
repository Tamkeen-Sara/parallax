// Scene colours for the three themes. The colours live in theme/themes.css as --scene-* tokens,
// like every other colour; this file reads them for the theme on <html> and adds the lighting
// numbers. Sage is the default: a deep sage ground, cream buildings and burgundy accents. It imports
// nothing from three, so pages may read it without loading the 3D code.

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
  /** Sky and ground colours of the hemisphere light, and the tint of glass screens. */
  sky: string;
  under: string;
  glass: string;
  bloom: number;
  hemi: number;
  sun: number;
  /** Whether light adds up (dark themes glow) or mixes normally (Sage stays matte). */
  additive: boolean;
}

const LIGHT: Record<Theme, Pick<ScenePalette, "bloom" | "hemi" | "sun" | "additive">> = {
  parchment: { bloom: 0.2, hemi: 0.55, sun: 0.95, additive: false },
  midnight: { bloom: 1.0, hemi: 0.75, sun: 0.7, additive: true },
  ink: { bloom: 0.9, hemi: 0.7, sun: 0.65, additive: true },
};

const TOKEN: Record<Exclude<keyof ScenePalette, "bloom" | "hemi" | "sun" | "additive">, string> = {
  bg: "--scene-bg",
  ground: "--scene-ground",
  grid: "--scene-grid",
  bld: "--scene-bld",
  bldTop: "--scene-bld-top",
  edge: "--scene-edge",
  person: "--scene-person",
  accent: "--scene-accent",
  alert: "--scene-alert",
  fog: "--scene-fog",
  text: "--scene-text",
  chip: "--scene-chip",
  sky: "--scene-sky",
  under: "--scene-under",
  glass: "--scene-glass",
};

/** The scene palette of the theme now on <html>, read from its CSS tokens. */
export function readPalette(theme: Theme): ScenePalette {
  const css = getComputedStyle(document.documentElement);
  const colours = Object.fromEntries(Object.entries(TOKEN).map(([k, v]) => [k, css.getPropertyValue(v).trim()])) as Record<keyof typeof TOKEN, string>;
  return { ...colours, ...LIGHT[theme] };
}

function currentTheme(): Theme {
  const t = document.documentElement.dataset.theme;
  return t === "midnight" || t === "ink" ? t : "parchment";
}

/** The palette of the theme on <html>, following a change made on the profile or the public header. */
export function useScenePalette(): ScenePalette {
  const [theme, setTheme] = useState<Theme>(currentTheme);
  const [pal, setPal] = useState<ScenePalette>(() => readPalette(currentTheme()));
  useEffect(() => setPal(readPalette(theme)), [theme]);
  useEffect(() => {
    const obs = new MutationObserver(() => setTheme(currentTheme()));
    obs.observe(document.documentElement, { attributes: true, attributeFilter: ["data-theme"] });
    return () => obs.disconnect();
  }, []);
  return pal;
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
