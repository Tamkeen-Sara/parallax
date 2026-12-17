import { describe, expect, it } from "vitest";
import { chartPoints } from "./ResultsPage";

// The chart math itself is tested in components/charts.test.tsx, alongside Training's reuse of
// the same plot. This only confirms the page still re-exports it for anything that imports it
// from here.
describe("ResultsPage re-exports chartPoints", () => {
  it("is the same function the shared chart module exports", () => {
    expect(typeof chartPoints).toBe("function");
    expect(chartPoints({ columns: ["x", "y"], rows: [[1, 2]] }, { x: "x", y: "y" })).toEqual([{ x: 1, y: 2, lo: null, hi: null, marked: false }]);
  });
});
