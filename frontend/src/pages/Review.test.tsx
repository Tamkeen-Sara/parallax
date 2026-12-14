// End to end on the review screen with the keyboard only (arrow keys and Enter, no edit mode): ten items of each view, against a mock
// of the annotation API that records what the screen sends. It checks that every decision arrives
// with input event times, that condition A shows no proposal, and that nothing marks gold.
import { act, cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { MemoryRouter } from "react-router-dom";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import ReviewPage from "./Review";
import { SessionProvider } from "../session";

type View = "identity_pair" | "attribute" | "event_clip" | "description";
const SPACES: Record<View, string[]> = {
  identity_pair: ["same", "different", "cannot_tell", "bad_tracklet", "not_a_person"],
  attribute: ["none", "jacket", "coat", "shawl"],
  event_clip: ["fall", "fight", "running", "normal"],
  description: [],
};

function makeItems(view: View) {
  return Array.from({ length: 10 }, (_, i) => ({
    item_id: `${view}:${i}`,
    task: `t_${view}`,
    view,
    unit: { kind: "x", refs: [{ tracklet_id: "c1:1:0", start_s: 0, end_s: 4 }] },
    label_space: SPACES[view],
    evidence: { "pair.similarity": 0.8 },
    scene: { camera_id: "cam01", hour: 9 },
    media: [] as { kind: string; track?: number; url: string }[],
    position: i + 1,
    completed: i,
    total: 10,
    study_id: "s1",
    // Every third item is condition A: no proposal at all.
    ...(i % 3 === 0 ? {} : { proposal: { label: SPACES[view][0] ?? "a person in a red kameez", reason: "test", confidence: 0.7 } }),
  }));
}

let queue: ReturnType<typeof makeItems> = [];
let submitted: Record<string, unknown>[] = [];

function mockFetch() {
  return vi.fn(async (url: string, init?: RequestInit) => {
    const ok = (body: unknown) => new Response(JSON.stringify(body), { status: 200, headers: { "Content-Type": "application/json" } });
    if (url.startsWith("/api/auth/me")) return ok({ pseudonym: "ann01", roles: ["annotator"] });
    if (url.startsWith("/api/annotate/studies")) return ok([{ study_id: "s1", tasks: ["t"], items: queue.length }]);
    if (url.startsWith("/api/annotate/next")) return ok(queue[submitted.length] ?? { done: true, study_id: "s1" });
    if (url.startsWith("/api/annotate/submit")) {
      submitted.push(JSON.parse(String(init?.body)));
      return ok({ review_id: `r${submitted.length}`, seconds: 1.5, idle_seconds: 0 });
    }
    return new Response("{}", { status: 404 });
  });
}

const press = async (key: string) => {
  await act(async () => {
    window.dispatchEvent(new KeyboardEvent("keydown", { key }));
  });
};

beforeEach(() => {
  submitted = [];
  sessionStorage.setItem("parallax-session", "token");
  vi.stubGlobal("fetch", mockFetch());
});
afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
});

// Runs first on purpose: once a page has been drawn in this file the gap it checks no longer shows.
describe("a key pressed the moment an item appears", () => {
  it("acts on the item on the screen", async () => {
    queue = makeItems("identity_pair").slice(0, 2);
    // The observer runs as soon as the item is drawn, before the browser does anything else.
    const pressed: string[] = [];
    const seen = new MutationObserver(() => {
      const shown = document.querySelector(".review-counter")?.textContent?.match(/Item (\d+)/)?.[1];
      if (!shown || pressed.includes(shown)) return;
      pressed.push(shown);
      window.dispatchEvent(new KeyboardEvent("keydown", { key: "ArrowDown" }));
    });
    seen.observe(document.body, { childList: true, subtree: true, characterData: true });
    render(
      <MemoryRouter>
        <SessionProvider>
          <ReviewPage />
        </SessionProvider>
      </MemoryRouter>,
    );
    await waitFor(() => expect(pressed).toContain("1"));
    await press("Enter");
    await waitFor(() => expect(submitted).toHaveLength(1));
    seen.disconnect();
    expect(submitted[0]).toMatchObject({ item_id: "identity_pair:0", final_label: "different" });
  });
});

describe.each(["identity_pair", "attribute", "event_clip", "description"] as View[])("keyboard only, %s view", (view) => {
  it("reviews ten items with the keyboard", async () => {
    queue = makeItems(view);
    render(
      <MemoryRouter>
        <SessionProvider>
          <ReviewPage />
        </SessionProvider>
      </MemoryRouter>,
    );
    for (let i = 0; i < 10; i++) {
      await waitFor(() =>
        expect(document.querySelector(".review-counter")?.textContent?.replace(/\s+/g, " ")).toContain(`Item ${i + 1} of 10`),
      );
      const item = queue[i];
      const text = document.body.textContent ?? "";
      expect(text.toLowerCase()).not.toContain("gold");
      if (!item.proposal) expect(screen.queryByText("Proposal")).toBeNull();
      if (view === "description") {
        // In condition A there is no proposed text, so the annotator writes one first.
        if (!item.proposal) {
          const box = document.querySelector("textarea") as HTMLTextAreaElement;
          await act(async () => {
            fireEvent.change(box, { target: { value: "a person in a grey coat with a backpack" } });
          });
        }
        await press("Enter");
      } else if (item.proposal) {
        // Enter accepts the highlighted proposal; Down then Enter changes it to the next label.
        if (i % 2 === 0) await press("Enter");
        else {
          await press("ArrowDown");
          await press("Enter");
        }
      } else {
        await press("ArrowDown");
        await press("Enter");
      }
      await waitFor(() => expect(submitted.length).toBe(i + 1));
    }
    await waitFor(() => expect(screen.getByText(/share of this study is done/)).toBeTruthy());
    expect(submitted).toHaveLength(10);
    for (const s of submitted) {
      expect((s.event_times_ms as number[]).length).toBeGreaterThanOrEqual(2);
      expect(["accepted", "edited", "unsure"]).toContain(s.action);
    }
    const editedInA = submitted.filter((_, i) => i % 3 === 0 && view !== "description");
    for (const s of editedInA) expect(s.final_label).toBe(SPACES[view][1]);
  });
});

describe("mouse use and playable tracklets", () => {
  it("lets the annotator click a label, save it, and play both tracklets", async () => {
    queue = makeItems("identity_pair").map((it) => ({
      ...it,
      proposal: { label: "same", reason: "test", confidence: 0.7 },
      media: [0, 0, 0, 1, 1, 1].map((track, i) => ({ kind: "image", track, url: `/api/annotate/media/x/${i}` })),
    }));
    render(
      <MemoryRouter>
        <SessionProvider>
          <ReviewPage />
        </SessionProvider>
      </MemoryRouter>,
    );
    await waitFor(() => expect(screen.getByText("First tracklet")).toBeTruthy());
    expect(screen.getByText("Second tracklet")).toBeTruthy();
    expect(screen.getAllByRole("button", { name: "Play" }).length).toBeGreaterThan(0);
    expect(screen.getByText(/How alike they look/)).toBeTruthy();
    await act(async () => {
      fireEvent.click(screen.getByRole("option", { name: /Different people/ }));
    });
    await act(async () => {
      fireEvent.click(screen.getByRole("button", { name: "Confirm" }));
    });
    await waitFor(() => expect(submitted).toHaveLength(1));
    expect(submitted[0].action).toBe("edited");
    expect(submitted[0].final_label).toBe("different");
  });
});

describe("the one list of choices", () => {
  it("ends with Not sure, which Up from the first choice reaches and Enter records", async () => {
    queue = makeItems("attribute").map((it) => ({ ...it, proposal: { label: "none", reason: "test", confidence: 0.7 } }));
    render(
      <MemoryRouter>
        <SessionProvider>
          <ReviewPage />
        </SessionProvider>
      </MemoryRouter>,
    );
    await waitFor(() => expect(screen.getByRole("option", { name: /Not sure/ })).toBeTruthy());
    await press("ArrowUp");
    await press("Enter");
    await waitFor(() => expect(submitted).toHaveLength(1));
    expect(submitted[0].action).toBe("unsure");
  });
});

describe("real clips", () => {
  it("plays a clip for each tracklet and shows the system label only with a proposal", async () => {
    queue = makeItems("identity_pair").map((it, i) => ({
      ...it,
      media: [
        { kind: "clip", track: 0, url: "/api/annotate/clip/x/0" },
        { kind: "clip", track: 1, url: "/api/annotate/clip/x/1" },
      ] as { kind: string; track?: number; url: string }[],
      ...(i === 0 ? {} : { system_labels: [{ track: 0, id: "P7", verdict: "known" }, { track: 1, id: "P7", verdict: "known" }] }),
    })) as typeof queue;
    render(
      <MemoryRouter>
        <SessionProvider>
          <ReviewPage />
        </SessionProvider>
      </MemoryRouter>,
    );
    await waitFor(() => expect(document.querySelectorAll("video.clip").length).toBe(2));
    // Item 1 is the blind condition: no system label may appear.
    expect(document.body.textContent).not.toContain("System label");
    expect(screen.getByText(/Orange box/)).toBeTruthy();
    await press("Enter");
    await waitFor(() => expect(submitted).toHaveLength(1));
    await waitFor(() => expect(document.body.textContent).toContain("System label: P7 (known)"));
  });
});
