// Where a replayed identity is at each moment: on the ground, on a camera without a model, or between.
import { describe, expect, it } from "vitest";
import type { IdentityPath } from "./api";
import { buildReplay } from "./replay";

const path: IdentityPath = {
  global_id: "P1",
  site_id: "meva_a",
  segments: [
    // Walks north on G339 from (0, 0) to (0, 10) over 10 s; scene z is minus north.
    { tracklet_id: "t1", camera_id: "G339", start_ts: 100, end_ts: 110, clip: "", ground_path: [{ ts: 100, east: 0, north: 0 }, { ts: 110, east: 0, north: 10 }] },
    // Then 30 s later on G299, a camera with no model.
    { tracklet_id: "t2", camera_id: "G299", start_ts: 140, end_ts: 150, clip: "", ground_path: null },
  ],
  moves: [{ from_camera: "G339", to_camera: "G299", left_ts: 110, arrived_ts: 140, transit_s: 30 }],
  cameras: ["G299", "G339"],
  ground_segments: 1,
  ground_note: "1 of 2 sightings are on cameras without a camera model, so they have no ground path",
  source: "test",
};

describe("trajectory replay", () => {
  const r = buildReplay(path)!;

  it("spans the first sighting to the last", () => {
    expect([r.t0, r.t1]).toEqual([100, 150]);
    expect(r.points.map((p) => [p.x, p.z])).toEqual([[0, -0], [0, -10]]);
  });

  it("interpolates the position on a modelled camera", () => {
    const s = r.at(105);
    expect(s.segment?.camera_id).toBe("G339");
    expect(s.marker?.[0]).toBe(0);
    expect(s.marker?.[1]).toBeCloseTo(-5);
    expect(s.passed).toBe(1);
  });

  it("names the move between cameras and gives no position there", () => {
    const s = r.at(120);
    expect(s.segment).toBeNull();
    expect(s.marker).toBeNull();
    expect(s.move?.to_camera).toBe("G299");
    expect(s.passed).toBe(2);
  });

  it("gives the camera but no position on a camera without a model", () => {
    const s = r.at(145);
    expect(s.segment?.camera_id).toBe("G299");
    expect(s.marker).toBeNull();
  });

  it("has nothing to replay without sightings", () => {
    expect(buildReplay({ ...path, segments: [], moves: [] })).toBeNull();
  });
});
