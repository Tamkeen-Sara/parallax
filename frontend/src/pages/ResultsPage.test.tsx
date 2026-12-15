import { describe, expect, it } from "vitest";
import { chartPoints } from "./ResultsPage";

// The results chart reads its points from the table it sits above, so the picture and the numbers
// can never disagree.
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
