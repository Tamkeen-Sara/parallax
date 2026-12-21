// The "By photo" panel: it states the privacy rules, blocks a search until the reason and the time
// window are given, sends them as multipart form data, and shows results with Module 2's own verdict.
import { act, cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { MemoryRouter } from "react-router-dom";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import SearchPage, { PhotoSearchPage } from "./Search";
import { SiteProvider } from "../cameras";
import { SessionProvider } from "../session";

let posted: { url: string; form: FormData } | null = null;
let signedInRoles: string[] = ["operator"];

function mockFetch() {
  return vi.fn(async (url: string, init?: RequestInit) => {
    const ok = (body: unknown) => new Response(JSON.stringify(body), { status: 200, headers: { "Content-Type": "application/json" } });
    if (url.startsWith("/api/cameras")) return ok([{ camera_id: "cam01", name: "Library gate", location: "", site: "s", fps: 0, frames: 0, running: false }]);
    if (url.startsWith("/api/health")) return ok({ status: "ok" });
    if (url.startsWith("/api/auth/me")) return ok({ pseudonym: "op01", roles: signedInRoles, site_roles: { "*": signedInRoles } });
    if (url === "/api/search/image") {
      posted = { url, form: init?.body as FormData };
      return ok({
        results: [
          { tracklet_id: "cam01:1:0", score: 0.83, camera_id: "cam01", ts: 1_700_000_000, end_ts: null, thumb_ref: null, clip_url: "/api/clip?tracklet_id=cam01:1:0", module2_verdict: "unknown", module2_id: "P7" },
          { tracklet_id: "cam01:2:0", score: 0.41, camera_id: "cam01", ts: 1_700_000_100, end_ts: null, thumb_ref: null, clip_url: "/api/clip?tracklet_id=cam01:2:0", module2_verdict: null, module2_id: null },
        ],
        searched_tracklets: 9,
        faces_masked: true,
        logged: true,
        score_meaning: "The score is the cosine similarity of clothing and body appearance.",
        embedder: "test",
      });
    }
    return new Response("{}", { status: 404 });
  });
}

beforeEach(() => {
  posted = null;
  signedInRoles = ["operator"];
  vi.stubGlobal("fetch", mockFetch());
});
afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
});

const show = () =>
  render(
    <MemoryRouter>
      <SessionProvider>
        <SiteProvider>
          <SearchPage />
        </SiteProvider>
      </SessionProvider>
    </MemoryRouter>,
  );

const open = async () => {
  render(
    <MemoryRouter>
      <SessionProvider>
        <SiteProvider>
          <PhotoSearchPage />
        </SiteProvider>
      </SessionProvider>
    </MemoryRouter>,
  );
  await screen.findByRole("button", { name: "Search by photo" });
};

describe("search for a viewer", () => {
  it("offers text search but not search by photo", async () => {
    signedInRoles = ["viewer"];
    show();
    await waitFor(() => expect(screen.queryAllByRole("button").length).toBeGreaterThan(0));
    await act(async () => {
      await new Promise((r) => setTimeout(r, 20));
    });
    expect(screen.queryByRole("button", { name: "By photo" })).toBeNull();
  });
});

describe("search by photo", () => {
  it("says faces are used by default and the search is logged, and blocks a search without reason or window", async () => {
    await open();
    expect(screen.getByRole("note").textContent).toMatch(/Faces are used/);
    expect(screen.getByRole("note").textContent).toMatch(/audit log/);
    const submit = screen.getByRole("button", { name: "Search by photo" }) as HTMLButtonElement;
    expect(submit.disabled).toBe(true);
    const file = new File([new Uint8Array([1, 2, 3])], "person.jpg", { type: "image/jpeg" });
    await act(async () => {
      fireEvent.change(screen.getByLabelText("Photo file"), { target: { files: [file] } });
    });
    expect(submit.disabled).toBe(true);
    await act(async () => {
      fireEvent.change(screen.getByPlaceholderText(/Lost property/), { target: { value: "short" } });
    });
    expect(submit.disabled).toBe(true);
  });

  it("sends the photo, reason and window and lists results with the Module 2 verdict", async () => {
    await open();
    const file = new File([new Uint8Array([1, 2, 3])], "person.jpg", { type: "image/jpeg" });
    await act(async () => {
      fireEvent.change(screen.getByLabelText("Photo file"), { target: { files: [file] } });
      fireEvent.change(screen.getByPlaceholderText(/Lost property/), { target: { value: "Lost property near the library" } });
      const dates = document.querySelectorAll('input[type="datetime-local"]');
      fireEvent.change(dates[0], { target: { value: "2026-11-01T08:00" } });
      fireEvent.change(dates[1], { target: { value: "2026-11-01T18:00" } });
    });
    const submit = screen.getByRole("button", { name: "Search by photo" }) as HTMLButtonElement;
    expect(submit.disabled).toBe(false);
    await act(async () => {
      fireEvent.click(submit);
    });
    await waitFor(() => expect(posted).not.toBeNull());
    const f = posted!.form;
    expect(f.get("reason")).toBe("Lost property near the library");
    expect(Number(f.get("ts_to"))).toBeGreaterThan(Number(f.get("ts_from")));
    expect((f.get("photo") as File).name).toBe("person.jpg");
    await waitFor(() => expect(screen.getByText(/cosine similarity/)).toBeTruthy());
    expect(screen.getByText("83%")).toBeTruthy();
    expect(screen.getAllByRole("button", { name: "Watch clip" })).toHaveLength(2);
    expect(document.body.textContent).toMatch(/2 of 9 tracklets/);
  });
});
