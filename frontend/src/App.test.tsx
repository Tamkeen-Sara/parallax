// Role based routing: what each kind of user sees first, and what they cannot open.
import { cleanup, render, screen, waitFor } from "@testing-library/react";
import { MemoryRouter } from "react-router-dom";
import { afterEach, describe, expect, it, vi } from "vitest";
import App from "./App";

function serve(me: { pseudonym: string; roles: string[] } | null) {
  vi.stubGlobal(
    "fetch",
    vi.fn(async (url: string) => {
      const ok = (b: unknown) => new Response(JSON.stringify(b), { status: 200, headers: { "Content-Type": "application/json" } });
      if (url.startsWith("/api/auth/config")) return ok({ google_client_id: null, allow_signup: true, reset_delivery: "admin", required: true, allowed_email_domains: [], roles: [] });
      if (url.startsWith("/api/auth/me")) return me ? ok(me) : new Response(JSON.stringify({ detail: "Sign in first." }), { status: 401 });
      if (url.startsWith("/api/annotate/studies")) return ok([{ study_id: "s1", tasks: ["identity_pair"], items: 10, done: 3 }]);
      if (url.startsWith("/api/users")) return ok([]);
      return ok([]);
    }),
  );
  vi.stubGlobal("WebSocket", class { close() {} addEventListener() {} });
}

const at = (path: string) =>
  render(
    <MemoryRouter initialEntries={[path]}>
      <App />
    </MemoryRouter>,
  );

afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
});

describe("roles", () => {
  it("shows the public home page when signed out, and sends console pages to sign in", async () => {
    serve(null);
    at("/");
    await waitFor(() => expect(document.querySelector(".lp-title")?.textContent).toContain("says what it rests on."));
    expect(screen.getAllByText("Request access").length).toBeGreaterThan(0);
    cleanup();
    serve(null);
    at("/live");
    await waitFor(() => expect(screen.getByRole("heading", { name: "Sign in" })).toBeTruthy());
  });

  it("keeps the home page open when signed in, with a way back into the console", async () => {
    serve({ pseudonym: "ann01", roles: ["annotator"] });
    at("/");
    await waitFor(() => expect(screen.getAllByText("Open the console").length).toBeGreaterThan(0));
    expect(screen.queryByText("Request access")).toBeNull();
  });

  it("gives an annotator My work and keeps them off the desk", async () => {
    serve({ pseudonym: "ann01", roles: ["annotator"] });
    at("/work");
    await waitFor(() => expect(screen.getByText("Hello, ann01")).toBeTruthy());
    await waitFor(() => expect(document.querySelector(".study-card")?.textContent).toContain("3 of 10 reviewed"));
    const rail = document.querySelector(".sidebar")?.textContent ?? "";
    expect(rail).toContain("My work");
    expect(rail).not.toContain("Live");
    cleanup();
    serve({ pseudonym: "ann01", roles: ["annotator"] });
    at("/cases");
    await waitFor(() => expect(screen.getByText("Not part of your role")).toBeTruthy());
  });

  it("gives an operator the desk but not administration", async () => {
    serve({ pseudonym: "op01", roles: ["operator"] });
    at("/admin/users");
    await waitFor(() => expect(screen.getByText("Not part of your role")).toBeTruthy());
    const rail = document.querySelector(".sidebar")?.textContent ?? "";
    expect(rail).toContain("Live");
    expect(rail).toContain("Cases");
    expect(rail).not.toContain("Users");
    expect(rail).not.toContain("My work");
  });
});
