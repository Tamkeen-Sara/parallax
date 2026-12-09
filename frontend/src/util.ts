import { useCallback, useEffect, useRef, useState } from "react";

const dateFmt = new Intl.DateTimeFormat(undefined, { day: "2-digit", month: "short" });
const timeFmt = new Intl.DateTimeFormat(undefined, { hour: "2-digit", minute: "2-digit", second: "2-digit", hour12: false });
const shortTimeFmt = new Intl.DateTimeFormat(undefined, { hour: "2-digit", minute: "2-digit", hour12: false });
const dayFmt = new Intl.DateTimeFormat(undefined, { weekday: "short", day: "2-digit", month: "short" });

function toDate(ts: number | null | undefined): Date | null {
  if (ts === null || ts === undefined || !Number.isFinite(ts)) return null;
  return new Date(ts * 1000);
}

// Full local date and time, because the demo footage spans several days.
export function fmtDateTime(ts: number | null | undefined): string {
  const d = toDate(ts);
  return d ? `${dateFmt.format(d)}, ${timeFmt.format(d)}` : "Not recorded";
}

/** Seconds since the epoch from a datetime-local input, read in the browser's zone like the formatters above. */
export function toTs(v: string): number | undefined {
  if (!v) return undefined;
  const t = new Date(v).getTime();
  return Number.isFinite(t) ? t / 1000 : undefined;
}

export function fmtTime(ts: number | null | undefined): string {
  const d = toDate(ts);
  return d ? timeFmt.format(d) : "";
}

export function fmtShortTime(ts: number | null | undefined): string {
  const d = toDate(ts);
  return d ? shortTimeFmt.format(d) : "";
}

export function fmtDay(ts: number | null | undefined): string {
  const d = toDate(ts);
  return d ? dayFmt.format(d) : "";
}

export function fmtDate(ts: number | null | undefined): string {
  const d = toDate(ts);
  return d ? dateFmt.format(d) : "";
}

export function dayKey(ts: number): string {
  const d = new Date(ts * 1000);
  return `${d.getFullYear()}-${d.getMonth() + 1}-${d.getDate()}`;
}

export function fmtDuration(seconds: number): string {
  if (!Number.isFinite(seconds) || seconds < 0) return "";
  if (seconds < 60) return `${Math.round(seconds)} s`;
  const m = Math.floor(seconds / 60);
  const s = Math.round(seconds % 60);
  if (m < 60) return s ? `${m} min ${s} s` : `${m} min`;
  const h = Math.floor(m / 60);
  return `${h} h ${m % 60} min`;
}

export function fmtNumber(v: unknown, digits = 2): string {
  if (typeof v !== "number" || !Number.isFinite(v)) return v === null || v === undefined ? "" : String(v);
  if (Number.isInteger(v)) return v.toLocaleString();
  return v.toFixed(digits);
}

export function fmtPct(v: number | null | undefined, digits = 0): string {
  if (typeof v !== "number" || !Number.isFinite(v)) return "";
  return `${(v * 100).toFixed(digits)}%`;
}

export function fmtUsd(v: number | null | undefined): string {
  if (typeof v !== "number" || !Number.isFinite(v)) return "$0.00";
  return v < 1 ? `$${v.toFixed(3)}` : `$${v.toFixed(2)}`;
}

export function humanize(s: string | null | undefined): string {
  if (!s) return "";
  const t = s.replace(/_/g, " ");
  return t.charAt(0).toUpperCase() + t.slice(1);
}

export interface AsyncState<T> {
  data: T | undefined;
  error: string | null;
  loading: boolean;
  reload: () => void;
  setData: (fn: (prev: T | undefined) => T | undefined) => void;
}

// Runs an async loader on mount and whenever deps change, with optional polling.
export function useAsync<T>(loader: () => Promise<T>, deps: unknown[], pollMs?: number): AsyncState<T> {
  const [data, setDataState] = useState<T | undefined>(undefined);
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState(true);
  const [tick, setTick] = useState(0);
  const loaderRef = useRef(loader);
  loaderRef.current = loader;

  useEffect(() => {
    let alive = true;
    const run = (first: boolean) => {
      if (first) setLoading(true);
      loaderRef
        .current()
        .then((d) => {
          if (!alive) return;
          setDataState(d);
          setError(null);
        })
        .catch((e: unknown) => {
          if (!alive) return;
          setError(e instanceof Error ? e.message : String(e));
        })
        .finally(() => {
          if (alive) setLoading(false);
        });
    };
    run(true);
    const id = pollMs ? window.setInterval(() => run(false), pollMs) : undefined;
    return () => {
      alive = false;
      if (id) window.clearInterval(id);
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [...deps, tick, pollMs]);

  const reload = useCallback(() => setTick((t) => t + 1), []);
  const setData = useCallback((fn: (prev: T | undefined) => T | undefined) => setDataState(fn), []);
  return { data, error, loading, reload, setData };
}

// Stable colour index for a camera id so every screen tints a camera the same way.
export function cameraHue(cameraId: string): number {
  let h = 0;
  for (let i = 0; i < cameraId.length; i++) h = (h * 31 + cameraId.charCodeAt(i)) >>> 0;
  const hues = [205, 160, 265, 35, 320, 185, 95, 240];
  return hues[h % hues.length];
}
