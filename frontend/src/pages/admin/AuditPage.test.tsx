import { describe, expect, it } from "vitest";
import { byKind } from "./AuditPage";
import type { AuditRecord } from "../../api";

// The breakdown above the audit table ranks counts by kind and folds a long tail into "Other",
// so the chart never grows a series for every rare action.
function rec(kind: string): AuditRecord {
  return { seq: 0, ts: 0, kind, group: "sign_in", actor: "p1", payload: {} };
}

describe("audit log kind breakdown", () => {
  it("ranks kinds by count, largest first, with known kinds given their label", () => {
    const records = [rec("auth.sign_in"), rec("auth.sign_in"), rec("auth.approved")];
    expect(byKind(records)).toEqual([
      { label: "Signed in", count: 2 },
      { label: "Set roles", count: 1 },
    ]);
  });

  it("folds anything past the top seven kinds into Other", () => {
    const kinds = ["a", "b", "c", "d", "e", "f", "g", "h", "i"];
    const records = kinds.flatMap((k, i) => Array(kinds.length - i).fill(rec(k)));
    const rows = byKind(records);
    expect(rows).toHaveLength(8);
    expect(rows[7]).toEqual({ label: "Other", count: 1 + 2 });
  });

  it("is empty for no records", () => {
    expect(byKind([])).toEqual([]);
  });
});
