// The footage days and per camera series behind the analytics screen.
import { afterEach, describe, expect, it } from "vitest";
import { niceTop, seriesPerCamera, siteDays } from "./analytics";
import { setSiteTimeZone } from "./util";

afterEach(() => {
  setSiteTimeZone(null);
});

describe("analytics helpers", () => {
  it("splits a range into the site's own calendar days", () => {
    setSiteTimeZone("Etc/GMT+4"); // MEVA site A, UTC-4.
    // 2018-03-07 23:30 to 2018-03-09 01:00 on the site's clock.
    const lo = Date.UTC(2018, 2, 8, 3, 30) / 1000;
    const hi = Date.UTC(2018, 2, 9, 5, 0) / 1000;
    const days = siteDays(lo, hi);
    expect(days.map((d) => d.key)).toEqual(["2018-3-7", "2018-3-8", "2018-3-9"]);
    expect(days[1].start).toBe(Date.UTC(2018, 2, 8, 4, 0) / 1000);
    expect(days[1].end - days[1].start).toBe(86400);
    expect(days[0].end).toBe(days[1].start);
  });

  it("follows a clock change, where a day is 23 hours long", () => {
    setSiteTimeZone("America/New_York");
    const lo = Date.UTC(2018, 2, 11, 12) / 1000; // 11 March 2018, the spring change.
    const [d] = siteDays(lo, lo);
    expect(d.key).toBe("2018-3-11");
    expect(d.end - d.start).toBe(23 * 3600);
  });

  it("has no days without a range", () => {
    expect(siteDays(null, null)).toEqual([]);
    expect(siteDays(10, 5)).toEqual([]);
  });

  it("groups bins per camera, busiest first, with the time of the peak", () => {
    const s = seriesPerCamera([
      { camera_id: "G1", bin_start: 600, bin_end: 900, people: 2 },
      { camera_id: "G2", bin_start: 0, bin_end: 300, people: 5 },
      { camera_id: "G1", bin_start: 0, bin_end: 300, people: 3 },
    ]);
    expect(s.map((x) => [x.camera_id, x.peak, x.peakAt])).toEqual([
      ["G2", 5, 0],
      ["G1", 3, 0],
    ]);
    expect(s[1].bins.map((b) => b.bin_start)).toEqual([0, 600]);
  });

  it("rounds the axis top up to a whole, round count", () => {
    expect([0, 1, 3, 7, 12, 23, 180].map(niceTop)).toEqual([1, 1, 5, 10, 20, 25, 200]);
  });
});
