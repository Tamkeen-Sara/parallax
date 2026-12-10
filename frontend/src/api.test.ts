import { afterEach, describe, expect, it } from "vitest";
import { adoptSiteFromAddress, currentSite, setCurrentSite, withSite } from "./api";

afterEach(() => setCurrentSite(null));

describe("choosing a site from the page address", () => {
  it("makes ?site= in the address the tab's site, for API calls and for the cookie that images use", () => {
    adoptSiteFromAddress("?site=chirla_b");
    expect(currentSite()).toBe("chirla_b");
    expect(withSite("/api/events?limit=5")).toBe("/api/events?limit=5&site=chirla_b");
    expect(document.cookie).toContain("parallax_site=chirla_b");
  });

  it("leaves the saved choice alone when the address names no site", () => {
    setCurrentSite("meva_a");
    adoptSiteFromAddress("?tab=alerts");
    expect(currentSite()).toBe("meva_a");
  });
});
