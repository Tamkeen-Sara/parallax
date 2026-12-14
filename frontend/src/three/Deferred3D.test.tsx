// The 3D code is fetched only after the first paint, and never without WebGL.
import { cleanup, render, screen } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import { deferred3D } from "./Deferred3D";

afterEach(() => {
  cleanup();
  vi.restoreAllMocks();
});

describe("deferred 3D", () => {
  it("shows the flat layout and never loads the scene without WebGL", async () => {
    // jsdom has no WebGL, so getContext returns null.
    const load = vi.fn(async () => ({ default: () => <p>scene</p> }));
    const Scene = deferred3D(load);
    render(<Scene fallback={<p>flat layout</p>} />);
    expect(screen.getByText("flat layout")).toBeTruthy();
    await new Promise((r) => setTimeout(r, 80));
    expect(load).not.toHaveBeenCalled();
    expect(screen.queryByText("scene")).toBeNull();
  });

  it("loads the scene after the first paint when WebGL is available", async () => {
    vi.spyOn(HTMLCanvasElement.prototype, "getContext").mockReturnValue({} as RenderingContext);
    const load = vi.fn(async () => ({ default: () => <p>scene</p> }));
    const Scene = deferred3D(load);
    render(<Scene fallback={<p>flat layout</p>} />);
    expect(load).not.toHaveBeenCalled();
    expect(await screen.findByText("scene")).toBeTruthy();
    expect(load).toHaveBeenCalledTimes(1);
  });
});
