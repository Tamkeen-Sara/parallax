// Footage times in the site's own time zone, whatever the browser's zone is.
import { afterEach, describe, expect, it } from "vitest";
import { dayKey, eventFacts, fmtDateTime, fmtTime, setSiteTimeZone, toInput, toTs, zoneLabel } from "./util";

// 7 March 2018, 15:05:00 UTC: 11:05 at MEVA site A (UTC-4), 20:05 in Pakistan (UTC+5).
const T = Date.UTC(2018, 2, 7, 15, 5, 0) / 1000;

describe("site time zone", () => {
  afterEach(() => setSiteTimeZone(undefined));

  it("shows a footage time as the site's cameras recorded it", () => {
    setSiteTimeZone("Etc/GMT+4");
    expect(fmtTime(T)).toBe("11:05:00");
    expect(zoneLabel(T)).toBe("UTC-4");
    setSiteTimeZone("Asia/Karachi");
    expect(fmtTime(T)).toBe("20:05:00");
    expect(zoneLabel(T)).toBe("UTC+5");
    expect(fmtDateTime(T)).toContain("20:05:00");
  });

  it("reads a typed time on the site's clock, and writes it back the same", () => {
    setSiteTimeZone("Etc/GMT+4");
    expect(toTs("2018-03-07T11:05")).toBe(T);
    expect(toInput(T)).toBe("2018-03-07T11:05");
    setSiteTimeZone("Asia/Karachi");
    expect(toTs("2018-03-07T20:05")).toBe(T);
    expect(toTs("not a time")).toBeUndefined();
  });

  it("groups by the site's calendar day", () => {
    // 02:00 UTC on 8 March is still 7 March at UTC-4.
    const late = Date.UTC(2018, 2, 8, 2, 0, 0) / 1000;
    setSiteTimeZone("Etc/GMT+4");
    expect(dayKey(late)).toBe("2018-3-7");
    setSiteTimeZone("Asia/Karachi");
    expect(dayKey(late)).toBe("2018-3-8");
  });

  it("keeps the current zone when the browser does not know the name", () => {
    setSiteTimeZone("Etc/GMT+4");
    expect(setSiteTimeZone("Mars/Olympus")).toBe(false);
    expect(fmtTime(T)).toBe("11:05:00");
  });
});

describe("eventFacts", () => {
  it("writes an abandoned object payload as labelled facts, never as JSON", () => {
    const facts = eventFacts({
      object_label: "suitcase",
      still_seconds: 10.4,
      owner_tracklet: "G508:139:729",
      tier1: "track rule: object still, owner moved away",
      tier2: { specialist: "rule:owner-departed", owner_known: true, p_harm: 0.55 },
      case_id: "case-1",
      bbox: [208.27, 552.55, 242.48, 637.34],
    });
    const byLabel = Object.fromEntries(facts);
    expect(facts[0][0]).toBe("Why it was flagged");
    expect(byLabel["Object"]).toBe("Suitcase");
    expect(byLabel["Left still for"]).toBe("10 s");
    expect(byLabel["Second look"]).toBe("Checked by the rule owner-departed, chance of harm 55%, the owner was tracked before leaving.");
    expect(byLabel["Box in the frame, pixels"]).toBe("208, 553, 242, 637");
    expect(facts.map(([k]) => k)).not.toContain("Case id");
    expect(facts.some(([, v]) => v.includes("{"))).toBe(false);
  });

  it("explains a missing fall measurement and keeps unknown keys readable", () => {
    const byLabel = Object.fromEntries(eventFacts({ torso_angle_deg: null, new_signal: { a: 1 } }));
    expect(byLabel["Torso angle from upright"]).toBe("Not measured, the pose was not visible");
    expect(byLabel["New signal"]).toBe("a 1");
  });
});
