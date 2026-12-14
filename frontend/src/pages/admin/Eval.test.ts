import { describe, expect, it } from "vitest";
import type { EvalRun } from "../../api";
import { runSummary, suitesOf } from "./Eval";

const run = (results: unknown[]): EvalRun => ({ run_id: "r1", results } as unknown as EvalRun);

describe("Evaluation run summary", () => {
  it("states what passed, what failed and what changed since the pinned version", () => {
    const suites = suitesOf(
      run([
        { suite: "market", status: "pass", metrics: { rank1: 0.94, mAP: 0.88 }, pass_marks: { rank1: ">=0.85" }, baseline_version: "v1", baseline_metrics: { rank1: 0.9, mAP: 0.88 } },
        { suite: "celeb", status: "fail", metrics: { rank1: 0.5 }, pass_marks: { rank1: ">=0.55" } },
        { suite: "avenue", status: "skipped", metrics: {}, reason: "dataset not found" },
      ]),
    );
    expect(suites[0].regression).toEqual({ rank1: expect.closeTo(0.04, 6), mAP: 0 });
    expect(suites[0].pinned_version).toBe("v1");
    expect(runSummary(suites)).toEqual([
      "Passed: market.",
      "Failed: celeb.",
      "Not scored, data or bundle missing: avenue.",
      "Changed since the pinned version: market rank1 +0.040.",
    ]);
  });

  it("says once that nothing can be compared when no version is pinned", () => {
    const lines = runSummary(suitesOf(run([{ suite: "m", status: "pass", metrics: { x: 1 }, pass_marks: { x: ">=0.5" } }])));
    expect(lines).toContain("No pinned version had been scored on these suites, so there is nothing to compare with yet.");
  });
});
