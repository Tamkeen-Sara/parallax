// Role based routing: what each kind of user sees first, and what they cannot open.
import { Strip } from "./pages/Review";
import { cleanup, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { MemoryRouter, useLocation } from "react-router-dom";
import { afterEach, describe, expect, it, vi } from "vitest";
import App from "./App";
import { REDIRECTS } from "./areas";
import { humanize } from "./util";

// One alert of each kind, as the engine stores them: two nobody took, one taken by someone else, two closed.
const alertOf = (id: string, kind: string, state: string, facts: object, subject = "G340", by = "opb02") => ({
  alert_id: id, rule_id: `rule-${kind}`, rule_name: `${kind} rule`, kind, severity: kind === "anomaly" ? "critical" : "medium", camera_id: "G340", location: "", ts: 1520438400, subject,
  source: "engine", refs: kind === "identity" ? ["t1"] : [], facts, state,
  history: [{ state: "raised", by: "engine", at: 1 }, ...(state === "raised" ? [] : [{ state, by, at: 2 }])],
});
const SITE_ALERTS = [
  alertOf("al-fall", "anomaly", "raised", { event_kind: "fall", outcome: "confirmed", score: 0.9 }, "E1"),
  alertOf("al-watch", "identity", "raised", { global_id: "P42", score: 0.71 }),
  alertOf("al-loiter", "movement", "acknowledged", { type: "loitering", dwell_s: 75 }),
  alertOf("al-busy", "analytics", "resolved", { metric: "occupancy", value: 31 }),
  alertOf("al-frozen", "health", "false_alarm", { check: "frozen", seconds: 45 }),
];

function serve(me: { pseudonym: string; roles: string[] } | null) {
  vi.stubGlobal(
    "fetch",
    vi.fn(async (url: string, init?: RequestInit) => {
      const ok = (b: unknown) => new Response(JSON.stringify(b), { status: 200, headers: { "Content-Type": "application/json" } });
      if (url.startsWith("/api/label/releases"))
        return ok({
          releases: [{
            release_id: "r-abc", name: "meva_a_falls", purpose: "fall proposals", working: false, counts: { admitted: 3, clips: 12, splits: { train: 9, test: 3 } },
            allows_public_release: false, manifest: null, dir: null, stages: ["gate"], models: [{ key: "anomaly/fall", version: "v2", name: "fall", production: true }], models_note: null,
          }],
        });
      if (url.startsWith("/api/label/quality"))
        return ok({
          file: "results/annotation_engine.json", engine_note: null, retraining: [], retraining_note: "The retraining loop has not run on this site yet",
          engine: {
            description: "Per task measurements.",
            tasks: { identity_pair: { task: "identity_pair", dataset: "CHIRLA", items_with_gold: 600, proposer_accuracy: 0.65, judge_accuracy: 0.635, final_gold_accuracy: 0.92, final_kappa: 0.85, simulated_review: { note: "simulated" } } },
            judges: { identity_pair_vlm: { task: "identity_pair_vlm", items: 600, dataset: "CHIRLA", agreement: 0.72, false_accept_rate: 0.476, threshold: 0.02, auto_accept_allowed: false, reason: "false accept rate above the threshold" } },
          },
        });
      if (url.startsWith("/api/timetable"))
        return ok({ configured: true, timezone: "Asia/Karachi", sections: ["DEMO-A"], rooms: ["Room 1"], cameras: { G340: "Room 1" } });
      if (url.startsWith("/api/analytics/")) {
        const name = url.slice("/api/analytics/".length).split("?")[0];
        const key = { class: "DEMO-A DS-101 2026-11-30 09:00", room: "Room 1", section: "DEMO-A", course_code: "DS-101", start: 1796011200, end: 1796014800, cameras: ["G340"] };
        const cf = { analytic: name, title: humanize(name), unit: "", site_id: "demo-classes", set: "campus", ts_from: null, ts_to: null, source: `source of ${name}`, ground_truth: `truth of ${name}` };
        const campus: Record<string, unknown> = {
          attendance: { ...cf, rows: [{ ...key, present: 22, peak_visible: 20, observed: true }] },
          punctuality: { ...cf, late_after_seconds: 600, early_exit_seconds: 600, rows: [{ ...key, present: 22, late: ["SA18"], early_exit: ["SA03", "SA04"], late_share: 0.05, early_exit_share: 0.09, late_ready: true, early_exit_ready: true }] },
          phones_and_heads_down: { ...cf, bin_seconds: 120, rows: [{ ...key, phone_share: 0.107, heads_down_share: 0.04, series: [{ bin_start: 1796011200, visible: 19, phones: 2, heads_down: 1 }] }] },
          teacher_activity: { ...cf, rows: [{ ...key, samples: 30, shares: { explaining: 0.6, at_board: 0.4 }, shares_note: null }] },
          object_share: { ...cf, rows: [{ ...key, students: 21, laptop_share: 0.52, bag_share: 0.81 }] },
          activity_mix: { ...cf, rows: [{ person: "SA01", samples: 122, shares: { using_phone: 0.27, writing: 0.1 } }] },
          room_state: { ...cf, rows: [{ camera_id: "G340", segments: [{ room_state: "class_in_progress", start: 1796011200, end: 1796014800 }], seconds: {}, agrees_with_timetable: 1, agrees_note: null }] },
          corridor_flows: { ...cf, rows: [{ camera_id: "G340", bin_start: 1796011200, in: 20, out: 0 }] },
          unusual_events: { ...cf, rows: [] },
        };
        if (name in campus) return ok(campus[name]);
        const frame = { analytic: name, title: humanize(name), unit: "", site_id: "meva_a", ts_from: 1520438400, ts_to: 1520524800, source: `source of ${name}`, ground_truth: `truth of ${name}` };
        const rows: Record<string, unknown> = {
          occupancy: {
            ...frame, bin_seconds: 900, peak_hours: [{ hour: 10, people: 4 }], hours: [{ hour: 9, people: 2 }, { hour: 10, people: 4 }],
            rows: [{ camera_id: "G340", bin_start: 1520438400, bin_end: 1520439300, people: 4 }, { camera_id: "G339", bin_start: 1520438400, bin_end: 1520439300, people: 1 }],
            peak_per_camera: [{ camera_id: "G340", bin_start: 1520438400, bin_end: 1520439300, people: 4 }],
            truth_check: { clips: [], clips_checked: 8, clips_below_lower_bound: 2, note: "A clip below its lower bound shows fewer people than the labels name" },
          },
          flows: { ...frame, identities: 3, rows: [{ from_camera: "G339", to_camera: "G340", moves: 5, people: 3, median_transit_s: 42, min_transit_s: 20 }] },
          dwell: { ...frame, visit_gap_seconds: 60, zones_from: "one zone per camera", rows: [{ zone: "G340", cameras: ["G340"], visits: 7, mean_s: 30, median_s: 25, p90_s: 80, max_s: 120 }] },
          activity_counts: { ...frame, rows: [{ camera_id: "G340", kind: "fall", count: 1 }], labelled: [{ camera_id: "G340", activity: "person_opens_door", count: 6 }], matched_note: "No detected kind has a MEVA activity counterpart yet" },
          unknown_rate: {
            ...frame, rows: [{ camera_id: "G340", known: 6, unknown: 2, ambiguous: 0, undecided: 1, unknown_rate: 0.25, unknown_rate_note: null }],
            site: { known: 6, unknown: 2, ambiguous: 0, undecided: 1, unknown_rate: 0.25, unknown_rate_note: null },
          },
          camera_health: { ...frame, window_seconds: 60, rows: [{ camera_id: "G340", recordings: 2, observed_s: 600, windows: 10, feeds_dropped: 1, health_alerts: {} }] },
        };
        return ok(rows[name]);
      }
      if (url.startsWith("/api/analytics"))
        return ok({ site_id: "meva_a", data_from: 1520438400, data_to: 1520611200, has_truth: true, has_timetable: false, analytics: [] });
      if (url.startsWith("/api/training/results"))
        return ok({
          models: [],
          reports: [
            { file: "agent_meva_a.json", title: "Reasoning agent on MEVA site A", module: "orchestrator", tables: [{ columns: ["Measure", "Value"], rows: [["Cases replayed exactly", "10 of 10"]] }], notes: ["No hosted model run exists on site A."] },
            { file: "annotation_engine.json", title: "Annotation engine on public data", tables: [], notes: [] },
            { file: "components.json", title: "Component reproduction", tables: [{ columns: ["Task", "Paper", "Ours", "Gap"], rows: [["C1", 0.954, 0.9525, -0.0015], ["C9", 0.5, 0.52, 0.02]] }], notes: [] },
          ],
        });
      if (url.startsWith("/api/sites"))
        return ok([
          { site_id: "meva_a", data_class: "public", cameras: 2, timezone: "Etc/GMT+4", roles: ["site_admin"], home: true },
          { site_id: "chirla_b", data_class: "public", cameras: 3, timezone: "Europe/Madrid", roles: ["operator"], home: false },
        ]);
      if (url.startsWith("/api/admin/site"))
        return ok({
          site: "meva_a", data_class: "public", timezone: "Etc/GMT+4", records_only: false,
          cameras: [{ camera_id: "G340", name: "MEVA G340", location: "MUTC admin", source: "file", recordings: 4, first: 1520438400, last: 1520784000 }],
          perception: { detector: "rfdetr", pose: "rtmpose", sample_fps: 5, cache: true },
          calibration: { loaded_at: 1765300000, source: "bundle", values: { tau_accept: 0.3985 }, embedder: "onnx:clip-reid", gait: "onnx:skeletongait", configured_file: null },
          agent: { provider: "openai_compatible", model: "qwen3:1.7b", fallback: "qwen3:1.7b" },
        });
      if (url.startsWith("/api/admin/data"))
        return ok({
          site: "meva_a", data_class: "public", checked_at: 1765300000,
          recordings: { files: 4, present: 3, bytes: 3 * 1024 * 1024 * 1024, streams: 0, missing: ["G340_day2.mp4"], days: ["2018-03-07", "2018-03-11"] },
          perception_cache: { present: true, bytes: 52428800, modified: 1765200000, name: "meva_a_cache.pkl" },
          store: { backend: "postgresql", counts: { tracklet: 3188, identity: 400, event: 12, alert: 3, case: 10 } },
          kaggle_runs: [
            { name: "fullres-crops-meva-a", kernel: "o/fullres-crops-meva-a", status: "complete", gpu: false, accelerator: null, started_at: 1765300000, finished_at: null, commit: "4e7d58e", datasets: ["o/parallax-code"], inputs: ["o/meva-site-a"], pushes: 1, error: null },
            { name: "site-replay-meva-a-gpu", kernel: "o/site-replay-meva-a-gpu", status: "failed", gpu: true, accelerator: "NvidiaTeslaT4", started_at: 1765200000, finished_at: null, commit: "be8a413", datasets: [], inputs: [], pushes: 2, error: "no GPU session" },
          ],
        });
      if (url.startsWith("/api/admin/audit")) {
        const all = [
          { seq: 9, ts: 1765300000, kind: "auth.approved", group: "accounts", actor: "auth", payload: { pseudonym: "opa01", roles: { meva_a: ["operator"] }, by: "adm01" } },
          { seq: 4, ts: 1765200000, kind: "auth.sign_in", group: "sign_in", actor: "auth", payload: { pseudonym: "opa01", how: "password" } },
        ];
        const g = new URL(url, "http://x").searchParams.get("group");
        const records = all.filter((r) => !g || r.group === g);
        return ok({ site: "meva_a", total: records.length, records, groups: ["sign_in", "accounts", "alerts", "corrections", "watchlist", "notifications"] });
      }
      if (url.startsWith("/api/alerts/test-signal")) {
        const b = JSON.parse(String(init?.body));
        return ok(b.kind === "anomaly" ? { raised: [{ alert_id: "al-1", rule_id: "default-anomaly", rule_name: "Confirmed anomalies", severity: "high" }], rules_checked: ["default-anomaly"] } : { raised: [], rules_checked: [] });
      }
      if (url.startsWith("/api/alerts/push-tokens/") && init?.method === "DELETE") return ok({ removed: "pt-1" });
      if (url.startsWith("/api/alerts/my-notifications") && init?.method === "PUT") return ok({ ...JSON.parse(String(init.body)), updated_at: 1765400000 });
      if (url.startsWith("/api/alerts/my-notifications"))
        return ok({
          pseudonym: "view01", site: "meva_a", push: { available: false, reason: "no Firebase project is configured (alerts.fcm_project_id)" },
          devices: [{ token_id: "pt-1", platform: "web", registered_at: 1765300000 }], preference: null,
          kinds: ["anomaly", "identity", "movement", "analytics", "health"], severities: ["info", "low", "medium", "high", "critical"],
        });
      if (url.startsWith("/api/alerts/summary")) return ok({ by_state: { raised: 2, acknowledged: 1, resolved: 0, false_alarm: 0 }, open_by_kind: {}, open_by_severity: {} });
      if (/^\/api\/alerts\/[^?]+\/(acknowledge|resolve|false-alarm)/.test(url)) {
        const [, id, step] = /^\/api\/alerts\/([^/]+)\/([a-z-]+)/.exec(url)!;
        const a = SITE_ALERTS.find((x) => x.alert_id === id)!;
        const state = step === "acknowledge" ? "acknowledged" : step === "resolve" ? "resolved" : "false_alarm";
        return ok({ ...a, state, history: [...a.history, { state, by: me?.pseudonym, at: 2, note: JSON.parse(String(init?.body)).note }] });
      }
      if (url.startsWith("/api/alerts?")) {
        const state = new URL(url, "http://x").searchParams.get("state");
        return ok(SITE_ALERTS.filter((a) => a.state === state));
      }
      if (url.startsWith("/api/alert-rules") && (init?.method === "POST" || init?.method === "PUT")) {
        const b = JSON.parse(String(init.body));
        if (/scarf/.test(b.name)) return new Response(JSON.stringify({ detail: "Alert rules may not use attire (headscarf)." }), { status: 400 });
        return ok({ rule_id: "rule-new", updated_by: "sadm01", updated_at: 1765300000, ...b });
      }
      if (url.startsWith("/api/alert-rules"))
        return ok([
          { rule_id: "default-anomaly", name: "Confirmed anomalies", kind: "anomaly", condition: { statuses: ["confirmed", "abnormal"] }, severity: "high", cooldown_s: 0, recipients: [{ role: "operator", channels: ["web"], min_severity: "info" }], enabled: true, updated_by: "system", updated_at: 1765200000 },
          { rule_id: "gate", name: "Gate loitering", kind: "movement", condition: { camera_id: "G340", type: "loitering", dwell_s: 60 }, severity: "medium", cooldown_s: 300, recipients: [], enabled: false, updated_by: "sadm01", updated_at: 1765200000 },
        ]);
      if (url.startsWith("/api/watchlist/history"))
        return ok([{ seq: 7, ts: 1765300000, kind: "watchlist_added", actor: "opa01", payload: { global_id: "P2", reason: "reported at the gate", via: "identity" } }]);
      if (url.startsWith("/api/watchlist") && init?.method === "POST") {
        const b = JSON.parse(String(init.body));
        return ok({ ...b, added_by: "opa01", added_at: 1765300000, updated_by: "opa01", updated_at: 1765300000, active: true });
      }
      if (url.startsWith("/api/watchlist"))
        return ok({
          max_days: 90, rules: [], now: 1765300000,
          entries: [{ global_id: "P2", reason: "reported at the gate", expires_at: 1765300000 + 5 * 86400, via: "identity", added_by: "opa01", added_at: 1765200000, updated_by: "opa01", updated_at: 1765200000, active: true }],
        });
      if (url.startsWith("/api/auth/config")) return ok({ google_client_id: null, allow_signup: true, reset_delivery: "admin", required: true, allowed_email_domains: [], roles: [] });
      if (url.startsWith("/api/auth/me")) return me ? ok(me) : new Response(JSON.stringify({ detail: "Sign in first." }), { status: 401 });
      if (url.startsWith("/api/annotate/studies")) return ok([{ study_id: "s1", tasks: ["identity_pair"], items: 10, done: 3 }]);
      if (url.startsWith("/api/users")) return ok([]);
      if (url.startsWith("/api/spatial/layout"))
        return ok({
          site_id: "meva_a",
          kind: "krtd",
          units: "m",
          cameras: [
            { camera_id: "G339", name: "G339", x: 0, z: 0, height_m: 6, yaw_rad: 0 },
            { camera_id: "G340", name: "G340", x: 40, z: -20, height_m: 8, yaw_rad: 1.2 },
          ],
          plan: null,
          without_position: ["G299"],
          source: "KRTD camera models of the site",
        });
      if (url.startsWith("/api/identities/P1/path"))
        return ok({
          global_id: "P1", site_id: "meva_a", cameras: ["G339", "G340"], ground_segments: 1, ground_note: "1 of 2 sightings are on cameras without a camera model, so they have no ground path", source: "Module 2 tracklets",
          segments: [
            { tracklet_id: "t1", camera_id: "G339", start_ts: 1520438400, end_ts: 1520438410, clip: "/api/clip?tracklet_id=t1", ground_path: [{ ts: 1520438400, east: 0, north: 0 }, { ts: 1520438410, east: 0, north: 10 }] },
            { tracklet_id: "t2", camera_id: "G340", start_ts: 1520438440, end_ts: 1520438450, clip: "/api/clip?tracklet_id=t2", ground_path: null },
          ],
          moves: [{ from_camera: "G339", to_camera: "G340", left_ts: 1520438410, arrived_ts: 1520438440, transit_s: 30 }],
        });
      if (url.startsWith("/api/cameras"))
        return ok([{ camera_id: "G340", name: "Bus stop", location: "South lot", site: "meva_a", fps: 4.5, frames: 1200, running: true, frame_ts: 1520438460, mode: "replay" }]);
      if (url.startsWith("/api/snapshot/") && url.includes("/raw"))
        return new Response(new Blob([new Uint8Array([1, 2, 3])], { type: "image/jpeg" }), { status: 200, headers: { "X-Frame-Width": "640", "X-Frame-Height": "360" } });
      if (url.startsWith("/api/metrics/live")) return ok({ fps: {}, frames: {}, tier_counts: {}, escalation_rate: 0, latency_ms: { G340: 84.2 }, api_cost_usd: 0, queue: 0 });
      if (url.startsWith("/api/events"))
        return ok([
          { event_id: "E1", kind: "fall", camera_id: "G340", ts_start: 1520438400, ts_end: 1520438401, severity: "high", status: "confirmed", tier: 2, payload: {} },
          ...(url.includes("camera_id=G340") || url.includes("status=")
            ? []
            : [{ event_id: "E2", kind: "loitering", camera_id: "G339", ts_start: 1520352000, ts_end: 1520352060, severity: "low", status: "flagged", tier: 1, payload: {} }]),
        ]);
      return ok([]);
    }),
  );
  vi.stubGlobal("WebSocket", class { close() {} addEventListener() {} });
}

function Where() {
  const { pathname, search } = useLocation();
  return <output data-testid="where">{`${pathname}${search}`}</output>;
}

const at = (path: string) =>
  render(
    <MemoryRouter initialEntries={[path]}>
      <App />
      <Where />
    </MemoryRouter>,
  );

const where = () => screen.getByTestId("where").textContent;

afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
});

describe("review evidence", () => {
  it("keeps the close-ups of a person under the wide video", async () => {
    vi.stubGlobal("fetch", async () => new Response(new Blob(["x"]), { status: 200 }));
    vi.stubGlobal("URL", Object.assign(URL, { createObjectURL: () => "blob:photo", revokeObjectURL: () => undefined }));
    render(<Strip urls={["/a", "/b"]} clipUrl="/clip" closeUps frame={0} caption="First tracklet" playing onToggle={() => undefined} />);
    expect(document.querySelector("video.clip")).toBeTruthy();
    await waitFor(() => expect(screen.getAllByAltText(/Close-up \d of 2/)).toHaveLength(2));
  });
});

describe("roles", () => {
  it("shows the public home page when signed out, and sends console pages to sign in", async () => {
    serve(null);
    at("/");
    await waitFor(() => expect(document.querySelector(".lp-title")?.textContent).toContain("one picture of what is happening"));
    expect(screen.getAllByText("Request access").length).toBeGreaterThan(0);
    cleanup();
    serve(null);
    at("/live");
    await waitFor(() => expect(screen.getByRole("heading", { name: "Sign in" })).toBeTruthy());
  });

  it("opens the live view from the hero, through sign in for a visitor", async () => {
    serve(null);
    at("/");
    const open = await screen.findByRole("button", { name: "Open the live view" });
    // jsdom has no WebGL, so there is no flight and the page goes straight on.
    fireEvent.click(open);
    await waitFor(() => expect(where()).toBe("/signin?next=%2Fmonitor%2Fsite"));
    expect(document.querySelector(".hero3d-stats")).toBeNull();
  });

  it("keeps the home page open when signed in, with a way back into the console", async () => {
    serve({ pseudonym: "ann01", roles: ["annotator"] });
    at("/");
    await waitFor(() => expect(screen.getAllByText("Open the console").length).toBeGreaterThan(0));
    expect(screen.queryByText("Request access")).toBeNull();
  });

  it("gives an annotator the Label area and keeps them off Monitor", async () => {
    serve({ pseudonym: "ann01", roles: ["annotator"] });
    at("/work");
    await waitFor(() => expect(screen.getByText("Hello, ann01")).toBeTruthy());
    expect(where()).toBe("/label");
    await waitFor(() => expect(document.querySelector(".study-card")?.textContent).toContain("3 of 10 reviewed"));
    const rail = document.querySelector(".rail")?.textContent ?? "";
    expect(rail).toContain("Label");
    expect(rail).toContain("Review");
    expect(rail).not.toContain("Monitor");
    cleanup();
    serve({ pseudonym: "ann01", roles: ["annotator"] });
    at("/cases");
    await waitFor(() => expect(screen.getByText("Not part of your role")).toBeTruthy());
    expect(where()).toBe("/investigate/cases");
  });

  it("reaches Notifications from the account menu in one click, not only through Profile", async () => {
    serve({ pseudonym: "op01", roles: ["operator"] });
    at("/monitor");
    await waitFor(() => expect(document.querySelector(".user-button")).toBeTruthy());
    fireEvent.click(document.querySelector(".user-button") as Element);
    const link = await screen.findByRole("menuitem", { name: "Notifications" });
    expect(link.getAttribute("href")).toBe("/profile/notifications");
  });

  it("lists Review for an administrator, who can be given items to review", async () => {
    serve({ pseudonym: "adm01", roles: ["admin"] });
    at("/label");
    await waitFor(() => expect(screen.getByRole("heading", { name: "Label" })).toBeTruthy());
    expect(document.querySelector('.rail a[href^="/label/review"]')).toBeTruthy();
  });

  it("gives an operator Monitor, Investigate and Insights but not Admin or Label", async () => {
    serve({ pseudonym: "op01", roles: ["operator"] });
    at("/admin/users");
    await waitFor(() => expect(screen.getByText("Not part of your role")).toBeTruthy());
    const rail = document.querySelector(".rail")?.textContent ?? "";
    for (const area of ["Monitor", "Investigate", "Insights"]) expect(rail).toContain(area);
    expect(rail).not.toContain("Admin");
    expect(rail).not.toContain("Label");
  });

  it("expands the open area to its screens and lands on a page that lists them", async () => {
    serve({ pseudonym: "op01", roles: ["operator"] });
    at("/investigate");
    await waitFor(() => expect(screen.getByRole("heading", { name: "Investigate" })).toBeTruthy());
    const rail = document.querySelector(".rail")?.textContent ?? "";
    expect(rail).toContain("Cases");
    expect(rail).toContain("Photo search");
    expect(rail).not.toContain("Live");
    expect(document.querySelector(".area-screens")?.textContent).toContain("Ask the agent");
  });

  it("shows the site from above without WebGL, and a camera's live feed on click", async () => {
    serve({ pseudonym: "op01", roles: ["operator"] });
    at("/monitor/site");
    await waitFor(() => expect(screen.getByRole("heading", { name: "Site in 3D" })).toBeTruthy());
    // jsdom has no WebGL, so the page shows its flat plan with both cameras.
    await waitFor(() => expect(document.querySelectorAll(".site3d-flat-cam").length).toBe(2));
    expect(document.querySelector(".site3d-flat-cam.alert")?.textContent).toContain("G340");
    expect(screen.getByText(/No position yet for G299/)).toBeTruthy();
    expect(document.querySelector(".site3d-alerts")?.textContent).toContain("Fall");
    fireEvent.click(screen.getByRole("button", { name: /G339/ }));
    const feed = await screen.findByAltText("Live feed of camera G339");
    expect(feed.getAttribute("src")).toBe("/api/stream/G339");
    expect(document.querySelector(".rail")?.textContent).toContain("Site in 3D");
  });

  it("opens one camera with its feed, health and events, and links it to the 3D view", async () => {
    serve({ pseudonym: "op01", roles: ["operator"] });
    vi.stubGlobal("URL", Object.assign(URL, { createObjectURL: () => "blob:camera-feed", revokeObjectURL: () => undefined }));
    at("/monitor/cameras/G340");
    const feed = await screen.findByAltText(/Live feed of camera G340/);
    expect(feed.getAttribute("src")).toMatch(/^blob:/);
    await waitFor(() => expect(screen.getByText("84 ms a frame")).toBeTruthy());
    expect(screen.getByText("4.5 frames a second")).toBeTruthy();
    expect(screen.getByText("Replay of recorded footage")).toBeTruthy();
    await waitFor(() => expect(document.querySelectorAll(".cam-timeline-dot").length).toBe(1));
    expect(document.querySelector(".cam-timeline-dot.sev-high")).toBeTruthy();
    expect(screen.getByRole("link", { name: "Fall" }).getAttribute("href")).toBe("/investigate/events/E1");
    fireEvent.click(screen.getByRole("link", { name: "Show on the site in 3D" }));
    await waitFor(() => expect(screen.getByTestId("where").textContent).toBe("/monitor/site?camera=G340"));
    // The 3D view opens with that camera in focus, its feed showing.
    expect((await screen.findByAltText("Live feed of camera G340")).getAttribute("src")).toBe("/api/stream/G340");
  });

  it("lists every event and filters by kind, camera and time", async () => {
    serve({ pseudonym: "op01", roles: ["operator"] });
    at("/investigate/events");
    await waitFor(() => expect(document.querySelectorAll(".events-table tbody tr").length).toBe(2));
    // Newest first: the fall of 7 March before the loitering of 6 March.
    expect(document.querySelector(".events-table tbody tr")?.textContent).toContain("Fall");
    fireEvent.change(screen.getByLabelText("Kind"), { target: { value: "loitering" } });
    await waitFor(() => expect(document.querySelectorAll(".events-table tbody tr").length).toBe(1));
    expect(screen.getByRole("link", { name: "Loitering" }).getAttribute("href")).toBe("/investigate/events/E2");
    fireEvent.click(screen.getByRole("button", { name: "Clear the filters" }));
    // A time window after both events leaves nothing, and the page says how to widen it.
    fireEvent.change(screen.getByLabelText("From"), { target: { value: "2018-03-20T00:00" } });
    expect(await screen.findByText("No event matches these filters")).toBeTruthy();
    expect(document.querySelector(".rail")?.textContent).toContain("Events");
  });

  it("shows label releases with their models, and keeps simulated review numbers apart", async () => {
    serve({ pseudonym: "sadm01", roles: ["site_admin"] });
    at("/label/releases");
    await waitFor(() => expect(screen.getByText("meva_a_falls")).toBeTruthy());
    expect(screen.getByText(/12 clips from 3 admitted sources; train 9, test 3/)).toBeTruthy();
    expect(screen.getByText(/anomaly\/fall v2 \(in production\)/)).toBeTruthy();
    expect(screen.getByText(/keep this release private/)).toBeTruthy();
    cleanup();
    serve({ pseudonym: "sadm01", roles: ["site_admin"] });
    at("/label/quality");
    await waitFor(() => expect(screen.getByText("Review columns (simulated)")).toBeTruthy());
    expect(screen.getByText("Every item goes to a person")).toBeTruthy();
    expect(screen.getByText(/has not run on this site yet/)).toBeTruthy();
  });

  it("keeps label releases from an operator", async () => {
    serve({ pseudonym: "op01", roles: ["operator"] });
    at("/label/releases");
    await waitFor(() => expect(screen.getByText("Not part of your role")).toBeTruthy());
  });

  it("lists the classes of a timetabled site and opens one, saying when the records are synthetic", async () => {
    serve({ pseudonym: "op01", roles: ["operator"] });
    at("/insights/classes");
    await waitFor(() => expect(screen.getByRole("button", { name: "DS-101 DEMO-A" })).toBeTruthy());
    expect(screen.getByText(/Late:/).parentElement?.textContent).toContain("SA18");
    expect(screen.getByText(/Left early:/).parentElement?.textContent).toContain("SA03, SA04");
    expect(screen.getByText(/Phones out: 10.7%/)).toBeTruthy();
    expect(screen.getByText("Explaining")).toBeTruthy();
    expect(screen.getByText("52%")).toBeTruthy();
    expect(screen.getByText("truth of attendance")).toBeTruthy();
  });

  it("shows the site analytics with their sources, and asks for one day", async () => {
    serve({ pseudonym: "view01", roles: ["viewer"] });
    at("/insights/analytics");
    await waitFor(() => expect(screen.getByText("4 people")).toBeTruthy());
    expect(document.querySelector(".an-tile-sub")?.textContent).toMatch(/^Bus stop, /);
    expect(screen.getAllByText("25.0%").length).toBe(2);
    expect(screen.getByText(/Checked on 8 labelled clips: 2 show fewer people/)).toBeTruthy();
    expect(screen.getByText("source of flows")).toBeTruthy();
    expect(screen.getByText("truth of camera_health")).toBeTruthy();
    expect(document.querySelectorAll(".an-rows .an-row").length).toBe(2);
    expect(screen.getByText("Person opens door")).toBeTruthy();
    const days = screen.getByLabelText("Day") as HTMLSelectElement;
    expect(days.options.length).toBeGreaterThan(1);
    fireEvent.change(days, { target: { value: days.options[1].value } });
    await waitFor(() => {
      const calls = (fetch as unknown as { mock: { calls: [string][] } }).mock.calls.map(([u]) => u);
      expect(calls.some((u) => u.startsWith("/api/analytics/occupancy?") && u.includes("ts_from=") && u.includes("bin_s=900"))).toBe(true);
    });
  });

  it("adds an identity found by photo search to the watchlist and warns when no rule uses it", async () => {
    serve({ pseudonym: "opa01", roles: ["operator"] });
    at("/investigate/watchlist?add=P5&via=photo");
    await waitFor(() => expect(screen.getByText("reported at the gate", { selector: "td" })).toBeTruthy());
    expect(screen.getByText(/No enabled alert rule uses the watchlist/)).toBeTruthy();
    expect(screen.getByText(/5 days left/)).toBeTruthy();
    expect(screen.getByText(/opa01/, { selector: "strong" })).toBeTruthy();
    expect((screen.getByLabelText("Identity") as HTMLInputElement).value).toBe("P5");
    expect(screen.getByText(/P5 was found by photo search; only the identity is kept/)).toBeTruthy();
    const add = screen.getByRole("button", { name: "Add to the watchlist" }) as HTMLButtonElement;
    expect(add.disabled).toBe(true);
    fireEvent.change(screen.getByLabelText("Reason"), { target: { value: "seen taking bags from the store" } });
    fireEvent.click(add);
    await waitFor(() => {
      const calls = (fetch as unknown as { mock: { calls: [string, RequestInit?][] } }).mock.calls;
      const post = calls.find(([u, i]) => u.startsWith("/api/watchlist") && i?.method === "POST");
      expect(post && JSON.parse(String(post[1]?.body))).toMatchObject({ global_id: "P5", reason: "seen taking bags from the store", via: "photo" });
    });
  });

  it("lists the alert rules in plain words and saves a new movement rule", async () => {
    serve({ pseudonym: "sadm01", roles: ["site_admin"] });
    at("/admin/rules");
    await waitFor(() => expect(screen.getByText("Gate loitering")).toBeTruthy());
    expect(screen.getByText("someone stays over 60 s on Bus stop")).toBeTruthy();
    expect(screen.getByText("nobody")).toBeTruthy();
    expect(screen.getByText("operators by web")).toBeTruthy();
    fireEvent.click(screen.getByRole("button", { name: "New rule" }));
    const form = within(screen.getByRole("form", { name: "New alert rule" }));
    fireEvent.change(form.getByLabelText("Name"), { target: { value: "Gate after hours" } });
    fireEvent.change(form.getByLabelText("Kind"), { target: { value: "movement" } });
    fireEvent.change(form.getByLabelText("Camera"), { target: { value: "G340" } });
    fireEvent.change(form.getByLabelText("Movement"), { target: { value: "after_hours" } });
    fireEvent.change(form.getByLabelText(/^Open hours/), { target: { value: "7.5, 18" } });
    fireEvent.change(form.getByLabelText(/^Zone/), { target: { value: "0,0; 100,0; 100,80" } });
    fireEvent.click(form.getByRole("button", { name: "Save rule" }));
    await waitFor(() => {
      const calls = (fetch as unknown as { mock: { calls: [string, RequestInit?][] } }).mock.calls;
      const post = calls.find(([u, i]) => u.startsWith("/api/alert-rules") && i?.method === "POST");
      expect(post && JSON.parse(String(post[1]?.body))).toMatchObject({
        name: "Gate after hours", kind: "movement", condition: { camera_id: "G340", type: "after_hours", hours: [7.5, 18], zone: [[0, 0], [100, 0], [100, 80]] },
      });
    });
  });

  it("shows why the server refused a rule and keeps the rules from an operator", async () => {
    serve({ pseudonym: "sadm01", roles: ["site_admin"] });
    at("/admin/rules");
    await waitFor(() => expect(screen.getByText("Gate loitering")).toBeTruthy());
    fireEvent.click(screen.getAllByRole("button", { name: "Edit" })[1]);
    fireEvent.change(within(screen.getByRole("form", { name: "Edit Gate loitering" })).getByLabelText("Name"), { target: { value: "Headscarf at the gate" } });
    fireEvent.click(screen.getByRole("button", { name: "Save rule" }));
    await waitFor(() => expect(screen.getByRole("alert").textContent).toMatch(/may not use attire/));
    cleanup();
    serve({ pseudonym: "op01", roles: ["operator"] });
    at("/admin/rules");
    await waitFor(() => expect(screen.getByText("Not part of your role")).toBeTruthy());
  });

  it("lists every results table with the components first and their gap to the paper", async () => {
    serve({ pseudonym: "sadm01", roles: ["site_admin"] });
    at("/admin/results");
    await waitFor(() => expect(screen.getByRole("heading", { name: "Component reproduction" })).toBeTruthy());
    const contents = within(screen.getByRole("navigation", { name: "Results tables" })).getAllByRole("link").map((l) => l.textContent);
    expect(contents[0]).toBe("Component reproduction");
    expect(screen.getByText("0.9525")).toBeTruthy();
    expect(screen.getByText("-0.0015").className).toContain("res-gap-below");
    expect(screen.getByText("+0.02").className).toContain("res-gap-above");
    expect(within(screen.getByRole("list", { name: "Limits of these numbers" })).getByText(/No hosted model run/)).toBeTruthy();
    expect(screen.getByRole("link", { name: "Pipeline quality" }).getAttribute("href")).toBe("/label/quality");
  });

  it("shows the sites a site administrator runs, with cameras, models and the calibration in use", async () => {
    serve({ pseudonym: "sadm01", roles: ["site_admin"] });
    at("/admin/sites");
    await waitFor(() => expect(screen.getByRole("heading", { name: "meva_a" })).toBeTruthy());
    expect(screen.queryByRole("heading", { name: "chirla_b" })).toBeNull();
    await waitFor(() => expect(screen.getByText("MEVA G340")).toBeTruthy());
    expect(screen.getByText("Uses the appearance bundle's calibration.")).toBeTruthy();
    expect(screen.getAllByText("qwen3:1.7b", { selector: "dd" })).toHaveLength(2);
  });

  it("lists the site's data and every Kaggle run, and filters the failed ones", async () => {
    serve({ pseudonym: "sadm01", roles: ["site_admin"] });
    at("/admin/data");
    await waitFor(() => expect(screen.getByText("3 of 4 found on disk")).toBeTruthy());
    expect(screen.getByText("Not found: G340_day2.mp4")).toBeTruthy();
    expect(screen.getByText("3.0 GB")).toBeTruthy();
    expect(screen.getByText("fullres-crops-meva-a")).toBeTruthy();
    fireEvent.change(screen.getByLabelText("Show"), { target: { value: "failed" } });
    expect(screen.queryByText("fullres-crops-meva-a")).toBeNull();
    expect(screen.getByText("no GPU session")).toBeTruthy();
  });

  it("reads the audit log newest first and filters it by kind", async () => {
    serve({ pseudonym: "sadm01", roles: ["site_admin"] });
    at("/admin/audit");
    await waitFor(() => expect(screen.getByRole("table")).toBeTruthy());
    const table = () => within(screen.getByRole("table"));
    expect(table().getByText("Set roles")).toBeTruthy();
    const rows = screen.getAllByRole("row").slice(1).map((r) => within(r).getAllByRole("cell")[2].textContent);
    expect(rows).toEqual(["Set roles", "Signed in"]);
    // The breakdown above the table counts the same kinds, so both appear there too.
    expect(screen.getByLabelText("Records by kind, in this filtered page")).toBeTruthy();
    fireEvent.change(screen.getByLabelText("Kind"), { target: { value: "sign_in" } });
    await waitFor(() => expect(table().queryByText("Set roles")).toBeNull());
    expect(table().getByText("Signed in")).toBeTruthy();
  });

  it("keeps sites, data and the audit log from an operator", async () => {
    serve({ pseudonym: "op01", roles: ["operator"] });
    for (const path of ["/admin/sites", "/admin/data", "/admin/audit"]) {
      cleanup();
      at(path);
      await waitFor(() => expect(screen.getByText("Not part of your role")).toBeTruthy());
    }
  });

  it("lets anyone choose which alerts reach them and remove a device after confirming", async () => {
    serve({ pseudonym: "view01", roles: ["viewer"] });
    at("/profile/notifications");
    await waitFor(() => expect(screen.getByText(/you receive every alert a rule sends you/)).toBeTruthy());
    expect(screen.getByText(/Push is not available on this site: no Firebase project/)).toBeTruthy();
    fireEvent.click(screen.getByLabelText("Camera health such as a feed going offline"));
    fireEvent.change(screen.getByLabelText("Severity"), { target: { value: "high" } });
    fireEvent.click(screen.getByRole("button", { name: "Save" }));
    await waitFor(() => expect(screen.getByText("Saved.")).toBeTruthy());
    const calls = (fetch as unknown as { mock: { calls: [string, RequestInit?][] } }).mock.calls;
    const saved = calls.find(([u, i]) => u.startsWith("/api/alerts/my-notifications") && i?.method === "PUT");
    expect(JSON.parse(String(saved?.[1]?.body))).toEqual({ kinds: ["anomaly", "identity", "movement", "analytics"], min_severity: "high" });
    fireEvent.click(screen.getByRole("button", { name: "Remove" }));
    expect(screen.getByText("Stop push to this device?")).toBeTruthy();
    fireEvent.click(screen.getByRole("button", { name: "Remove" }));
    await waitFor(() => expect(calls.some(([u, i]) => u.startsWith("/api/alerts/push-tokens/pt-1") && i?.method === "DELETE")).toBe(true));
  });

  it("tests a rule kind end to end and says when no rule of a kind is on", async () => {
    serve({ pseudonym: "sadm01", roles: ["site_admin"] });
    at("/admin/rules");
    await waitFor(() => expect(screen.getByRole("button", { name: "Test anomaly" })).toBeTruthy());
    fireEvent.click(screen.getByRole("button", { name: "Test anomaly" }));
    await waitFor(() => expect(screen.getByText(/Raised Confirmed anomalies \(high\)/)).toBeTruthy());
    const calls = (fetch as unknown as { mock: { calls: [string, RequestInit?][] } }).mock.calls;
    const sent = JSON.parse(String(calls.find(([u]) => u.startsWith("/api/alerts/test-signal"))?.[1]?.body));
    expect(sent.facts).toEqual({ event_kind: "fall", outcome: "confirmed", score: 1 });
    fireEvent.click(screen.getByRole("button", { name: "Test movement" }));
    await waitFor(() => expect(screen.getByText("No rule of this kind is on, so nothing would alert.")).toBeTruthy());
  });

  it("keeps the results from an operator", async () => {
    serve({ pseudonym: "op01", roles: ["operator"] });
    at("/admin/results");
    await waitFor(() => expect(screen.getByText("Not part of your role")).toBeTruthy());
  });

  it("does not offer the watchlist to a viewer", async () => {
    serve({ pseudonym: "view01", roles: ["viewer"] });
    at("/investigate/watchlist");
    await waitFor(() => expect(screen.getByText("Not part of your role")).toBeTruthy());
    expect(screen.queryByLabelText("Identity")).toBeNull();
  });

  it("replays an identity's path from above without WebGL, and jumps to a sighting", async () => {
    serve({ pseudonym: "op01", roles: ["operator"] });
    at("/investigate/people/P1/replay");
    await waitFor(() => expect(document.querySelector(".replay-flat")).toBeTruthy());
    expect(document.querySelector(".replay-flat-all")?.getAttribute("points")).toBe("0,0 0,-10");
    expect(screen.getByText(/placed on the ground from its camera model/)).toBeTruthy();
    expect(screen.getByText(/1 of 2 sightings are on cameras without a camera model/)).toBeTruthy();
    // Jumping to the second sighting lights its camera, which has no model and so no position.
    fireEvent.click(screen.getByRole("button", { name: "Bus stop" }));
    await waitFor(() => expect(screen.getByText(/which has no camera model, so the camera is lit/)).toBeTruthy());
    expect(document.querySelector(".site3d-flat-cam.on")?.textContent).toContain("G340");
    expect(document.querySelector(".replay-flat-marker")).toBeNull();
  });

  it("says so when the site has no camera with the id", async () => {
    serve({ pseudonym: "op01", roles: ["operator"] });
    at("/monitor/cameras/NOPE");
    expect(await screen.findByText("This site has no camera with that id")).toBeTruthy();
  });

  it("sends every old address to its new place, with parameters and query", async () => {
    const sample = (path: string) => path.replace(":id", "C1").replace(":gid", "P17").replace(":runId", "R9");
    for (const [from, to] of REDIRECTS) {
      serve({ pseudonym: "adm01", roles: ["admin"] });
      at(`${sample(from)}?q=1`);
      await waitFor(() => expect(where()).toBe(`${sample(to)}?q=1`));
      cleanup();
    }
  });

  it("shows every kind of alert in plain words, with what nobody has taken first", async () => {
    serve({ pseudonym: "opa01", roles: ["operator"] });
    at("/monitor/alerts");
    await screen.findByRole("listitem", { name: "Fall" });
    const cards = [...document.querySelectorAll(".alert-card h2")].map((h) => h.textContent);
    expect(cards).toEqual(["Fall", "Watchlist match", "Loitering"]);
    expect(screen.getByText(/recognised P42 from the watchlist/)).toBeTruthy();
    expect(screen.getByText("Someone stayed in the zone for 1 min 15 s.")).toBeTruthy();
    expect(screen.getByText("opb02 is on it.")).toBeTruthy();
    expect(screen.getByTitle("2 alerts nobody has taken yet").textContent).toBe("2");
    fireEvent.click(screen.getByRole("button", { name: "Closed" }));
    expect([...document.querySelectorAll(".alert-card h2")].map((h) => h.textContent)).toEqual(["Occupancy limit crossed", "Camera picture frozen"]);
    expect(screen.queryByRole("button", { name: "False alarm" })).toBeNull();
    fireEvent.change(screen.getByLabelText("Kind"), { target: { value: "health" } });
    expect(document.querySelectorAll(".alert-card").length).toBe(1);
  });

  it("takes an alert, then closes it with a note", async () => {
    serve({ pseudonym: "opa01", roles: ["operator"] });
    at("/monitor/alerts");
    const card = () => screen.getByRole("listitem", { name: "Fall" });
    await screen.findByRole("listitem", { name: "Fall" });
    fireEvent.click(within(card()).getByRole("button", { name: "I'm on it" }));
    await waitFor(() => expect(within(card()).getByText("opa01 is on it.")).toBeTruthy());
    fireEvent.click(within(card()).getByRole("button", { name: "False alarm" }));
    fireEvent.change(within(card()).getByLabelText(/What was it really/), { target: { value: "a jacket on a chair" } });
    fireEvent.click(within(card()).getByRole("button", { name: "Mark as false alarm" }));
    await waitFor(() => expect(screen.queryByRole("listitem", { name: "Fall" })).toBeNull());
    const calls = (fetch as unknown as { mock: { calls: [string, RequestInit?][] } }).mock.calls;
    const sent = calls.find(([u]) => u.startsWith("/api/alerts/al-fall/false-alarm"));
    expect(JSON.parse(String(sent?.[1]?.body))).toEqual({ note: "a jacket on a chair" });
    fireEvent.click(screen.getByRole("button", { name: "Mine" }));
    expect(within(card()).getByText(/False alarm, marked by opa01: a jacket on a chair/)).toBeTruthy();
  });

  it("lets a viewer read alerts but not act on them", async () => {
    serve({ pseudonym: "view01", roles: ["viewer"] });
    at("/monitor/alerts");
    const card = await screen.findByRole("listitem", { name: "Fall" });
    expect(within(card).getByRole("link", { name: "Open the evidence" })).toBeTruthy();
    expect(within(card).queryByRole("button", { name: "I'm on it" })).toBeNull();
  });

  it("offers an administrator only the studies that hold items of their own", async () => {
    serve({ pseudonym: "adm02", roles: ["admin"] });
    const inner = fetch as unknown as (u: string, i?: RequestInit) => Promise<Response>;
    const asked: string[] = [];
    vi.stubGlobal("fetch", async (u: string, i?: RequestInit) => {
      asked.push(u);
      return u.startsWith("/api/annotate/studies") ? new Response(JSON.stringify([{ study_id: "other", tasks: ["identity_pair"], items: 0, done: 0 }]), { status: 200 }) : inner(u, i);
    });
    at("/label/review");
    await screen.findByText(/You have no study assigned yet/);
    expect(asked.some((u) => u.startsWith("/api/annotate/next"))).toBe(false);
  });
});
