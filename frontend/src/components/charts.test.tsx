import { describe, expect, it } from "vitest";
import { chartPoints, isRatio } from "./charts";

// A metric table shows a meter beside a number only when that number is a ratio against its own
// whole; this is what decides that, for every page that reuses the same results chart.
describe("isRatio", () => {
  it("accepts a number from 0 to 1 inclusive", () => {
    expect(isRatio(0)).toBe(true);
    expect(isRatio(1)).toBe(true);
    expect(isRatio(0.734)).toBe(true);
  });

  it("rejects anything outside 0 to 1, and anything not a number", () => {
    expect(isRatio(-0.1)).toBe(false);
    expect(isRatio(1.5)).toBe(false);
    expect(isRatio("0.5")).toBe(false);
    expect(isRatio(null)).toBe(false);
    expect(isRatio(undefined)).toBe(false);
  });
});

describe("results chart points", () => {
  const table = {
    columns: ["Cost", "Wrong identity rate", "95% interval", "Abstention rate", "Chosen"],
    rows: [
      [1, 0.3, "0.213 to 0.412", 0, ""],
      [3, 0.076, "0.035 to 0.156", 0.468, "yes"],
      ["n/a", null, "", null, ""],
    ],
    chart: { x: "Abstention rate", y: "Wrong identity rate", interval: "95% interval", mark: "Chosen" },
  };

  it("takes x, y, the interval and the chosen row from the table", () => {
    const pts = chartPoints(table, table.chart);
    expect(pts).toEqual([
      { x: 0, y: 0.3, lo: 0.213, hi: 0.412, marked: false },
      { x: 0.468, y: 0.076, lo: 0.035, hi: 0.156, marked: true },
    ]);
  });

  it("draws nothing when a named column is missing", () => {
    expect(chartPoints(table, { x: "Abstention rate", y: "No such column" })).toEqual([]);
  });
});
