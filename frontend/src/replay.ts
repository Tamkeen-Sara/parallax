import type { IdentityPath, PathMove, PathSegment } from "./api";

// Where one identity is at a moment of its replay (Investigate, trajectory replay). Ground points come
// from the server already projected through the site's camera models; this file only interpolates
// between them in time and says where the person was when no ground position exists.

export interface ReplayPoint {
  x: number;
  z: number;
  ts: number;
  segment: number;
}

export interface ReplayState {
  /** Ground position in the scene frame (x east, z south), or null when it is not known. */
  marker: [number, number] | null;
  /** How many replay points lie at or before the moment. */
  passed: number;
  /** The sighting the moment falls in, if any. */
  segment: PathSegment | null;
  /** The move between cameras the moment falls in, if any. */
  move: PathMove | null;
}

export interface Replay {
  t0: number;
  t1: number;
  points: ReplayPoint[];
  at: (t: number) => ReplayState;
}

export function buildReplay(path: IdentityPath): Replay | null {
  const segs = path.segments;
  if (!segs.length) return null;
  const points: ReplayPoint[] = [];
  segs.forEach((s, i) => (s.ground_path ?? []).forEach((p) => points.push({ x: p.east, z: -p.north, ts: p.ts, segment: i })));
  points.sort((a, b) => a.ts - b.ts);
  const t0 = Math.min(...segs.map((s) => s.start_ts));
  const t1 = Math.max(...segs.map((s) => s.end_ts));

  const at = (t: number): ReplayState => {
    let passed = 0;
    while (passed < points.length && points[passed].ts <= t) passed++;
    const si = segs.findIndex((s) => s.start_ts <= t && t <= s.end_ts);
    const segment = si >= 0 ? segs[si] : null;
    const move = segment ? null : (path.moves.find((m) => m.left_ts < t && t < m.arrived_ts) ?? null);
    let marker: [number, number] | null = null;
    if (segment?.ground_path?.length) {
      // Between the two ground points of this sighting around t, or at the nearer end outside them.
      const own = points.filter((p) => p.segment === si);
      const after = own.findIndex((p) => p.ts >= t);
      if (after <= 0) {
        const p = own[after === 0 ? 0 : own.length - 1];
        marker = [p.x, p.z];
      } else {
        const a = own[after - 1];
        const b = own[after];
        const k = b.ts > a.ts ? (t - a.ts) / (b.ts - a.ts) : 0;
        marker = [a.x + (b.x - a.x) * k, a.z + (b.z - a.z) * k];
      }
    }
    return { marker, passed, segment, move };
  };
  return { t0, t1, points, at };
}
