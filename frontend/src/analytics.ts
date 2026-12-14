// Pure helpers of the analytics screen: the footage days a range covers, in the site's own time
// zone, and per camera series of the occupancy bins. Kept apart from the page so they are tested
// without a browser.
import type { OccupancyBin } from "./api";
import { dayKey, toTs } from "./util";

export interface SiteDay {
  key: string;
  /** Midnight at the start of the day on the site's clock, in Unix seconds. */
  start: number;
  /** Midnight at the end of the day, the start of the next one. */
  end: number;
}

const pad = (n: string) => n.padStart(2, "0");

/** Midnight on the site's clock of the day that holds ts. */
export function dayStart(ts: number): number {
  const [y, mo, d] = dayKey(ts).split("-");
  return toTs(`${y}-${pad(mo)}-${pad(d)}T00:00`) ?? ts;
}

/** Every site calendar day from the one holding lo to the one holding hi, oldest first. */
export function siteDays(lo: number | null | undefined, hi: number | null | undefined, max = 60): SiteDay[] {
  if (lo === null || lo === undefined || hi === null || hi === undefined || hi < lo) return [];
  const out: SiteDay[] = [];
  let start = dayStart(lo);
  while (start <= hi && out.length < max) {
    // A day is 23 to 25 hours long across a clock change, so the next one is found from 26 hours on.
    const end = dayStart(start + 26 * 3600);
    out.push({ key: dayKey(start), start, end });
    start = end;
  }
  return out;
}

export interface CameraSeries {
  camera_id: string;
  bins: OccupancyBin[];
  peak: number;
  /** People counted in the busiest bin, and when that bin started. */
  peakAt: number | null;
}

/** Occupancy bins grouped per camera, busiest camera first, then by id. */
export function seriesPerCamera(rows: OccupancyBin[]): CameraSeries[] {
  const by = new Map<string, OccupancyBin[]>();
  for (const r of rows) {
    const list = by.get(r.camera_id) ?? [];
    list.push(r);
    by.set(r.camera_id, list);
  }
  const out: CameraSeries[] = [];
  for (const [camera_id, bins] of by) {
    bins.sort((a, b) => a.bin_start - b.bin_start);
    let peak = 0;
    let peakAt: number | null = null;
    for (const b of bins) {
      if (b.people > peak) {
        peak = b.people;
        peakAt = b.bin_start;
      }
    }
    out.push({ camera_id, bins, peak, peakAt });
  }
  return out.sort((a, b) => b.peak - a.peak || a.camera_id.localeCompare(b.camera_id));
}

/** A round axis top for counts: at least 1, and a whole number. */
export function niceTop(v: number): number {
  if (v <= 1) return 1;
  const step = 10 ** Math.floor(Math.log10(v));
  for (const m of [1, 2, 2.5, 5, 10]) if (m * step >= v) return Math.ceil(m * step);
  return Math.ceil(v);
}
