// What an alert says about who decided it.
import { expect, it } from "vitest";
import { alertSentence } from "./alerts";
import type { SiteAlert } from "./api";

const verdict = (decided_by?: string | null) =>
  ({ kind: "anomaly", source: "anomaly", rule_name: "Confirmed anomalies", facts: { event_kind: "fall", outcome: "abnormal" }, decided_by }) as unknown as SiteAlert;

it("never presents the scripted planner's verdict as the agent's", () => {
  expect(alertSentence(verdict("qwen3:8b"))).toContain("The reasoning agent (qwen3:8b)");
  expect(alertSentence(verdict("scripted-offline-planner"))).toContain("not the reasoning agent");
  expect(alertSentence(verdict())).not.toContain("agent");
});
