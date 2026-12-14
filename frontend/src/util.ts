import { useCallback, useEffect, useRef, useState } from "react";

// Footage times are shown in the active site's own time zone (Settings.timezone on the server, sent
// with /api/health), not the browser's: site A was recorded at UTC minus four hours, and an operator
// in Pakistan must see the time the camera saw. Until the site's zone is known the browser's is used.
let siteZone: string | undefined;
let dateFmt: Intl.DateTimeFormat;
let timeFmt: Intl.DateTimeFormat;
let shortTimeFmt: Intl.DateTimeFormat;
let dayFmt: Intl.DateTimeFormat;
let partsFmt: Intl.DateTimeFormat;

function buildFormatters(timeZone: string | undefined): void {
  const z = timeZone ? { timeZone } : {};
  dateFmt = new Intl.DateTimeFormat(undefined, { ...z, day: "2-digit", month: "short" });
  timeFmt = new Intl.DateTimeFormat(undefined, { ...z, hour: "2-digit", minute: "2-digit", second: "2-digit", hour12: false });
  shortTimeFmt = new Intl.DateTimeFormat(undefined, { ...z, hour: "2-digit", minute: "2-digit", hour12: false });
  dayFmt = new Intl.DateTimeFormat(undefined, { ...z, weekday: "short", day: "2-digit", month: "short" });
  partsFmt = new Intl.DateTimeFormat("en-GB", { ...z, year: "numeric", month: "2-digit", day: "2-digit", hour: "2-digit", minute: "2-digit", second: "2-digit", hourCycle: "h23" });
}
buildFormatters(undefined);

/**
 * Use the active site's IANA time zone for every footage time formatted or read from here on.
 * Returns false and keeps the current zone when the browser does not know the name.
 */
export function setSiteTimeZone(timeZone: string | null | undefined): boolean {
  const tz = timeZone || undefined;
  if (tz === siteZone) return true;
  try {
    buildFormatters(tz);
  } catch {
    buildFormatters(siteZone);
    return false;
  }
  siteZone = tz;
  return true;
}

/** The zone footage times are shown in, or undefined for the browser's own. */
export function siteTimeZone(): string | undefined {
  return siteZone;
}

/**
 * The site's zone as a UTC offset at a given moment ("UTC-4", "UTC+5"), which reads more plainly than
 * a name such as Etc/GMT+4, whose sign is inverted by convention. Empty while the browser's zone is used.
 */
export function zoneLabel(ts?: number): string {
  if (!siteZone) return "";
  const at = new Date(ts !== undefined ? ts * 1000 : Date.now());
  const part = new Intl.DateTimeFormat("en-GB", { timeZone: siteZone, timeZoneName: "shortOffset" }).formatToParts(at).find((p) => p.type === "timeZoneName");
  const v = part?.value ?? "";
  return v === "GMT" ? "UTC" : v.replace(/^GMT/, "UTC");
}

/** Wall-clock fields of an instant in the site's zone. */
function wallClock(ms: number): { y: number; mo: number; d: number; h: number; mi: number; s: number } {
  const p: Record<string, number> = {};
  for (const part of partsFmt.formatToParts(new Date(ms))) if (part.type !== "literal") p[part.type] = Number(part.value);
  return { y: p.year, mo: p.month, d: p.day, h: p.hour, mi: p.minute, s: p.second };
}

function toDate(ts: number | null | undefined): Date | null {
  if (ts === null || ts === undefined || !Number.isFinite(ts)) return null;
  return new Date(ts * 1000);
}

// Full local date and time, because the demo footage spans several days.
export function fmtDateTime(ts: number | null | undefined): string {
  const d = toDate(ts);
  return d ? `${dateFmt.format(d)}, ${timeFmt.format(d)}` : "Not recorded";
}

/**
 * Seconds since the epoch from a datetime-local input ("2018-03-07T11:05"), read as a wall-clock time
 * in the site's zone, so a time typed from the footage overlay finds that footage.
 */
export function toTs(v: string): number | undefined {
  const m = /^(\d{4})-(\d{2})-(\d{2})T(\d{2}):(\d{2})(?::(\d{2}))?$/.exec(v);
  if (!m) return undefined;
  const [y, mo, d, h, mi, s] = m.slice(1).map((x) => Number(x ?? 0));
  const asUtc = Date.UTC(y, mo - 1, d, h, mi, s);
  if (!siteZone) {
    const t = new Date(y, mo - 1, d, h, mi, s).getTime();
    return Number.isFinite(t) ? t / 1000 : undefined;
  }
  // The zone's offset at that moment, found by formatting a first guess and correcting by the
  // difference; a second pass settles a guess that crossed a daylight saving change.
  let t = asUtc;
  for (let i = 0; i < 2; i++) {
    const w = wallClock(t);
    t += asUtc - Date.UTC(w.y, w.mo - 1, w.d, w.h, w.mi, w.s);
  }
  return t / 1000;
}

/** The datetime-local value ("2018-03-07T11:05") of an instant in the site's zone. */
export function toInput(ts: number): string {
  const w = wallClock(ts * 1000);
  const two = (n: number) => String(n).padStart(2, "0");
  return `${w.y}-${two(w.mo)}-${two(w.d)}T${two(w.h)}:${two(w.mi)}`;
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

/** The calendar day of an instant in the site's zone, as a key for grouping. */
export function dayKey(ts: number): string {
  const w = wallClock(ts * 1000);
  return `${w.y}-${w.mo}-${w.d}`;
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

// Turns the payload of a detection event into labelled facts a reader can understand, in place of
// raw JSON. Known keys from the anomaly module get their own wording; an unknown key still shows,
// with its name made readable and its value written out, so nothing a producer adds is hidden.
const EVENT_FACT_ORDER = ["tier1", "object_label", "still_seconds", "owner_tracklet", "torso_angle_deg", "hip_drop", "aspect", "seconds_since_upright", "tier2", "alerted", "acked_at", "bbox", "local_track_id"];
const EVENT_FACT_SKIP = new Set(["case_id", "acked_by"]);

function factValue(v: unknown): string {
  if (v === null || v === undefined || v === "") return "Not measured";
  if (typeof v === "boolean") return v ? "Yes" : "No";
  if (typeof v === "number") return Number.isInteger(v) ? String(v) : v.toFixed(2);
  if (Array.isArray(v)) return v.map(factValue).join(", ");
  if (typeof v === "object") return Object.entries(v as Record<string, unknown>).map(([k, x]) => `${humanize(k).toLowerCase()} ${factValue(x)}`).join("; ");
  return String(v);
}

function tier2Fact(t: Record<string, unknown>): string {
  const who = typeof t.specialist === "string" ? t.specialist.replace(/^rule:/, "the rule ") : "the specialist";
  const parts = [`Checked by ${who}`];
  if (typeof t.p_fall === "number") parts.push(`fall probability ${fmtPct(t.p_fall)}${t.above_threshold === false ? ", below its threshold" : t.above_threshold ? ", above its threshold" : ""}`);
  if (typeof t.p_harm === "number") parts.push(`chance of harm ${fmtPct(t.p_harm)}`);
  if (typeof t.owner_known === "boolean") parts.push(t.owner_known ? "the owner was tracked before leaving" : "no owner was tracked");
  return parts.join(", ") + ".";
}

export function eventFacts(payload: Record<string, unknown> | null | undefined): [string, string][] {
  const p = payload ?? {};
  const keys = Object.keys(p).filter((k) => !EVENT_FACT_SKIP.has(k));
  keys.sort((a, b) => {
    const ia = EVENT_FACT_ORDER.indexOf(a);
    const ib = EVENT_FACT_ORDER.indexOf(b);
    return (ia < 0 ? 99 : ia) - (ib < 0 ? 99 : ib) || a.localeCompare(b);
  });
  return keys.map((k): [string, string] => {
    const v = p[k];
    switch (k) {
      case "tier1":
        return ["Why it was flagged", humanize(String(v))];
      case "tier2":
        return ["Second look", v && typeof v === "object" ? tier2Fact(v as Record<string, unknown>) : factValue(v)];
      case "object_label":
        return ["Object", humanize(String(v))];
      case "still_seconds":
        return ["Left still for", typeof v === "number" ? fmtDuration(v) || "Under a second" : factValue(v)];
      case "owner_tracklet":
        return ["Owner's track", v ? String(v) : "No owner was seen with the object"];
      case "torso_angle_deg":
        return ["Torso angle from upright", typeof v === "number" ? `${Math.round(v)} degrees` : "Not measured, the pose was not visible"];
      case "hip_drop":
        return ["Hip drop, in body heights", factValue(v)];
      case "aspect":
        return ["Box width over height", factValue(v)];
      case "seconds_since_upright":
        return ["Time since last upright", typeof v === "number" ? fmtDuration(v) || "Under a second" : factValue(v)];
      case "alerted":
        return ["Alert sent", factValue(v)];
      case "acked_at":
        return ["Acknowledged at", typeof v === "number" ? fmtDateTime(v) : factValue(v)];
      case "bbox":
        return ["Box in the frame, pixels", Array.isArray(v) ? v.map((x) => Math.round(Number(x))).join(", ") : factValue(v)];
      case "local_track_id":
        return ["Track on this camera", factValue(v)];
      default:
        return [humanize(k), factValue(v)];
    }
  });
}
