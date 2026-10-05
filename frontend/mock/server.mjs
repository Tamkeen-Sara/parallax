// Mock Parallax backend for frontend development only. Not used in production.
// Serves the HTTP API from docs/CONTRACTS.md section 5 with fixture data, an MJPEG stream
// per camera, and a WebSocket at /ws that pushes tracks, alerts, events and metrics.
// It also serves frontend/dist at / when a build exists, like the FastAPI app will.
// Usage: npm run mock (listens on port 8000, or PORT).

import { createHash } from "node:crypto";
import { existsSync, readFileSync, statSync } from "node:fs";
import { createServer } from "node:http";
import { extname, join, dirname } from "node:path";
import { fileURLToPath } from "node:url";

const here = dirname(fileURLToPath(import.meta.url));
const FIX = join(here, "fixtures");
const DIST = join(here, "..", "dist");
const PORT = Number(process.env.PORT ?? 8000);

// Deterministic pseudo-random numbers so every run shows the same data.
let seed = 7;
const rand = () => {
  seed = (seed * 1103515245 + 12345) % 2147483648;
  return seed / 2147483648;
};
const pick = (a) => a[Math.floor(rand() * a.length)];
const at = (day, h, m, s = 0) => new Date(2026, 9, 5 + day, h, m, s).getTime() / 1000;
const sha = (s) => createHash("sha256").update(s).digest("hex");

const cameras = [
  { camera_id: "cam1", name: "Main gate", location: "Gate 2, H-12 entrance", site: "NUST H-12", fps: 12.4, frames: 0, running: true },
  { camera_id: "cam2", name: "SEECS corridor", location: "SEECS block, ground floor", site: "NUST H-12", fps: 11.8, frames: 0, running: true },
  { camera_id: "cam3", name: "Library stairs", location: "Central library, east stairwell", site: "NUST H-12", fps: 12.1, frames: 0, running: true },
  { camera_id: "cam4", name: "Cafeteria", location: "C3 cafeteria, seating hall", site: "NUST H-12", fps: 10.9, frames: 0, running: true },
];

const ATTRS = [
  { upper: "red shirt", lower: "dark trousers" },
  { upper: "white kameez", lower: "blue jeans" },
  { upper: "blue shirt", lower: "black trousers", bag: "backpack" },
  { upper: "green shirt", lower: "khaki trousers" },
  { upper: "yellow top", lower: "dark trousers", bag: "handbag" },
  { upper: "purple hoodie", lower: "black trousers" },
  { upper: "black jacket", lower: "black trousers", bag: "backpack" },
  { upper: "orange shirt", lower: "grey trousers" },
  { upper: "light blue shirt", lower: "black trousers" },
  { upper: "maroon dupatta", lower: "white shalwar" },
  { upper: "grey sweater", lower: "navy trousers" },
  { upper: "white shalwar kameez", lower: "white shalwar" },
];

// Trajectories: [day, camera, hour, minute, seconds in view, verdict].
const routes = {
  P3: [
    [0, "cam1", 9, 2, 40, "unknown"],
    [0, "cam2", 9, 4, 95, "known"],
    [0, "cam3", 9, 11, 60, "known"],
    [0, "cam4", 13, 5, 420, "known"],
    [1, "cam1", 8, 54, 35, "known"],
    [1, "cam2", 8, 57, 80, "ambiguous"],
    [1, "cam3", 9, 3, 55, "known"],
    [2, "cam2", 10, 14, 70, "known"],
    [2, "cam4", 12, 31, 610, "known"],
  ],
  P1: [
    [0, "cam2", 9, 6, 120, "unknown"],
    [0, "cam4", 12, 50, 900, "known"],
    [1, "cam2", 10, 12, 140, "known"],
  ],
  P7: [
    [0, "cam1", 9, 3, 30, "unknown"],
    [0, "cam3", 9, 20, 45, "known"],
  ],
};

const tracklets = [];
const identities = [];
for (let n = 1; n <= 12; n++) {
  const gid = `P${n}`;
  let route = routes[gid];
  if (!route) {
    route = [];
    const k = 1 + Math.floor(rand() * 4);
    for (let i = 0; i < k; i++) {
      route.push([Math.floor(rand() * 3), pick(cameras).camera_id, 8 + Math.floor(rand() * 7), Math.floor(rand() * 60), 20 + Math.floor(rand() * 300), i === 0 ? "unknown" : pick(["known", "known", "known", "ambiguous"])]);
    }
    route.sort((a, b) => at(a[0], a[2], a[3]) - at(b[0], b[2], b[3]));
  }
  const tl = route.map(([day, cam, h, m, dur, verdict], i) => {
    const start = at(day, h, m);
    const frame = Math.floor((start - at(day, 8, 0)) * 12);
    return {
      tracklet_id: `${cam}:${100 + n * 10 + i}:${frame}`,
      camera_id: cam,
      local_track_id: 100 + n * 10 + i,
      start_ts: start,
      end_ts: start + dur,
      n_frames: Math.round(dur * 12),
      n_kept_crops: Math.min(16, Math.round(dur / 4)),
      mean_score: 0.72 + rand() * 0.25,
      visibility: 0.6 + rand() * 0.4,
      walking_frames: Math.round(dur * 6),
      global_id: gid,
      verdict,
      thumb_ref: `crop_${n}`,
      attributes: ATTRS[n - 1],
    };
  });
  tracklets.push(...tl);
  const days = [...new Set(route.map((r) => r[0]))].map((d) => `2026-10-0${5 + d}`);
  identities.push({
    global_id: gid,
    provisional: tl.length === 1,
    sightings: tl.length,
    cameras: [...new Set(tl.map((t) => t.camera_id))],
    first_seen: tl[0].start_ts,
    last_seen: tl[tl.length - 1].end_ts,
    thumb_ref: `crop_${n}`,
    outfits: n === 3 ? 2 : 1,
    days,
  });
}

const tid = (gid, i = 0) => tracklets.filter((t) => t.global_id === gid)[i]?.tracklet_id;

const events = [
  { event_id: "E-2041", kind: "fall", camera_id: "cam3", ts_start: at(2, 9, 41, 12), severity: "high", tier: 3, status: "resolved", case_id: "C-118", tracks: ["P5"] },
  { event_id: "E-2040", kind: "abandoned_object", camera_id: "cam2", ts_start: at(2, 9, 22, 40), severity: "medium", tier: 3, status: "insufficient", case_id: "C-117", tracks: ["P9"] },
  { event_id: "E-2039", kind: "fight", camera_id: "cam4", ts_start: at(2, 9, 5, 3), severity: "critical", tier: 2, status: "confirmed", case_id: "C-116", tracks: ["P4", "P10"] },
  { event_id: "E-2038", kind: "unusual_motion", camera_id: "cam1", ts_start: at(2, 8, 58, 30), severity: "low", tier: 2, status: "closed_normal", tracks: ["P7"] },
  { event_id: "E-2037", kind: "loitering", camera_id: "cam3", ts_start: at(1, 18, 12, 0), severity: "medium", tier: 3, status: "unknown_kind", case_id: "C-115", tracks: ["P6"] },
  { event_id: "E-2036", kind: "running", camera_id: "cam2", ts_start: at(1, 14, 2, 10), severity: "info", tier: 1, status: "flagged", tracks: ["P8"], acked: true },
].map((e, i) => ({
  event_id: e.event_id,
  kind: e.kind,
  camera_id: e.camera_id,
  ts_start: e.ts_start,
  ts_end: e.ts_start + 6 + i * 3,
  frame_idx: 14000 + i * 731,
  tracklet_ids: e.tracks.map((g) => tid(g)).filter(Boolean),
  object_track_ids: e.kind === "abandoned_object" ? [4] : [],
  score: 0.62 + (i % 4) * 0.09,
  severity: e.severity,
  tier: e.tier,
  status: e.status,
  source_module: "anomaly",
  evidence_refs: [`frame_${e.camera_id}_${i % 6}`, `frame_${e.camera_id}_${(i + 2) % 6}`],
  payload: { ...(e.case_id ? { case_id: e.case_id } : {}), ...(e.acked ? { acked_by: "operator" } : {}), location: cameras.find((c) => c.camera_id === e.camera_id).location },
}));

const claim = (id, text, source, confidence, status, refs = [], direct = false, supports = []) => ({
  claim_id: id,
  text,
  source,
  direct_data: direct,
  confidence,
  evidence_refs: refs,
  status,
  supports,
});

const cases = [
  {
    case_id: "C-118",
    origin: "event",
    event_id: "E-2041",
    question: null,
    opened_at: at(2, 9, 41, 20),
    closed_at: at(2, 9, 41, 51),
    verdict: "abnormal",
    severity: "high",
    explanation: [
      { text: "P5 descended the east stairwell and lost footing on the third step from the landing.", cites: ["C1", "C2"] },
      { text: "The person stayed on the floor for 41 seconds without attempting to stand, which exceeds the 20 second persistence window for a fall.", cites: ["C3"] },
      { text: "No other person was within two metres, so this is not consistent with a push or a fight.", cites: ["C4"] },
      { text: "Severity is high because the stairwell is a known injury location and nobody came to help.", cites: ["C3", "C5"] },
    ],
    claims: [
      claim("C1", "Tracklet cam3:150 belongs to P5, matched by appearance at 0.86 with a 0.21 margin.", "reid.match", 0.86, "verified", ["crop_5"], true),
      claim("C2", "Pose keypoints show the hip height dropping by 64 percent within 0.8 seconds.", "anomaly.pose_window", 0.91, "verified", ["frame_cam3_1", "frame_cam3_2"], false, ["C1"]),
      claim("C3", "The person was horizontal for 41 seconds after the drop.", "anomaly.persistence", 0.88, "verified", ["frame_cam3_3"], true),
      claim("C4", "No other tracked person was within two metres during the event window.", "store.tracks_near", 0.95, "verified", [], true),
      claim("C5", "A vision model described the scene as a person sitting on the stairs to rest.", "vlm.describe", 0.34, "rejected", ["frame_cam3_4"], false),
    ],
    rounds: 3,
    cost_usd: 0.0123,
    model: "claude-sonnet-4-5",
    guardrail_notes: ["Claim C5 contradicted two verified claims and was rejected.", "Faces were not sent to the external model; only body crops and keypoints."],
  },
  {
    case_id: "C-117",
    origin: "event",
    event_id: "E-2040",
    question: null,
    opened_at: at(2, 9, 22, 50),
    closed_at: at(2, 9, 23, 30),
    verdict: "insufficient",
    severity: "medium",
    explanation: [
      { text: "A black bag has been stationary near the SEECS notice board for 6 minutes.", cites: ["C1"] },
      { text: "The person who carried it in could not be identified with confidence; two identities match within the ambiguity margin.", cites: ["C2", "C3"] },
      { text: "The case is routed to an operator because ownership cannot be established from the footage.", cites: [] },
    ],
    claims: [
      claim("C1", "Object track 4, label backpack, stationary for 362 seconds.", "anomaly.object_rule", 0.93, "verified", ["frame_cam2_2"], true),
      claim("C2", "The carrier matches P9 with score 0.71.", "reid.match", 0.71, "unclear", ["crop_9"], true),
      claim("C3", "The carrier matches P11 with score 0.69.", "reid.match", 0.69, "unclear", ["crop_11"], true),
    ],
    rounds: 4,
    cost_usd: 0.0187,
    model: "claude-sonnet-4-5",
    guardrail_notes: ["Abstained: the top two identity candidates were within the 0.05 margin."],
  },
  {
    case_id: "C-116",
    origin: "event",
    event_id: "E-2039",
    question: null,
    opened_at: at(2, 9, 5, 10),
    closed_at: at(2, 9, 5, 18),
    verdict: "abnormal",
    severity: "critical",
    explanation: [
      { text: "Two people exchanged repeated strikes near the cafeteria counter for 9 seconds.", cites: ["C1", "C2"] },
      { text: "Bystanders moved away from the pair, which supports a real altercation rather than play.", cites: ["C3"] },
    ],
    claims: [
      claim("C1", "Aggression classifier score 0.94 over three consecutive windows.", "anomaly.aggression", 0.94, "verified", ["frame_cam4_0", "frame_cam4_1"]),
      claim("C2", "Participants are P4 and P10.", "reid.match", 0.82, "verified", ["crop_4", "crop_10"], true),
      claim("C3", "Five nearby tracks increased their distance from the pair by more than two metres.", "store.tracks_near", 0.87, "verified", [], true, ["C1"]),
    ],
    rounds: 1,
    cost_usd: 0,
    model: "tier2-rules",
    guardrail_notes: [],
  },
  {
    case_id: "C-115",
    origin: "event",
    event_id: "E-2037",
    question: null,
    opened_at: at(1, 18, 12, 10),
    closed_at: at(1, 18, 13, 2),
    verdict: "unknown_kind",
    severity: "medium",
    explanation: [
      { text: "P6 stayed in the stairwell for 14 minutes after the library closed, moving between landings.", cites: ["C1"] },
      { text: "This does not match a known event kind, so it is kept for an operator to name.", cites: ["C2"] },
    ],
    claims: [
      claim("C1", "P6 was in view on cam3 from 18:12 to 18:26.", "store.tracklets", 0.97, "verified", ["crop_6", "frame_cam3_5"], true),
      claim("C2", "No event classifier exceeded its threshold.", "anomaly.scores", 0.8, "candidate", [], true),
    ],
    rounds: 2,
    cost_usd: 0.0061,
    model: "claude-sonnet-4-5",
    guardrail_notes: [],
  },
];

function makeLog(c) {
  let prev = "0".repeat(64);
  const kinds = [
    ["case_open", "orchestrator", { origin: c.origin, event_id: c.event_id }],
    ["prompt", "orchestrator", { model: c.model, tokens: 1840, round: 1 }],
    ["tool_call", "agent", { tool: "reid.match", args: { tracklet_id: "cam3:150" } }],
    ["tool_result", "reid", { global_id: "P5", score: 0.86, margin: 0.21 }],
    ["response", "agent", { round: 1, claims: c.claims.length }],
    ["verdict", "orchestrator", { verdict: c.verdict, severity: c.severity }],
  ];
  return kinds.map(([kind, actor, payload], i) => {
    const body = { seq: 4000 + i, ts: c.opened_at + i * 4, kind, actor, case_id: c.case_id, payload, prev };
    const hash = sha(prev + JSON.stringify(body));
    prev = hash;
    return { ...body, hash };
  });
}
const logs = Object.fromEntries(cases.map((c) => [c.case_id, makeLog(c)]));
for (const c of cases) c.log_head = logs[c.case_id][logs[c.case_id].length - 1].hash;

const activity = [];
for (let day = 0; day < 3; day++) {
  for (const cam of cameras) {
    for (let w = 0; w < 5; w++) {
      const start = at(day, 9, w * 5);
      const inWin = tracklets.filter((t) => t.camera_id === cam.camera_id && Math.floor((t.start_ts - at(day, 0, 0)) / 86400) === 0).slice(0, 3);
      const persons = 1 + Math.floor(rand() * 7);
      const evs = rand() > 0.85 ? 1 : 0;
      activity.push({
        camera_id: cam.camera_id,
        window_start: start,
        window_end: start + 300,
        persons,
        events: evs,
        text: `${persons} ${persons === 1 ? "person" : "people"} passed through ${cam.name}${evs ? ", one flagged for unusual motion" : ""}. ${pick(["Mostly walking towards the academic block.", "Brief stops near the notice board.", "Steady flow, no crowding.", "Two groups crossed in opposite directions."])}`,
        detail_hash: sha(`${cam.camera_id}${start}`).slice(0, 16),
        entries: (inWin.length ? inWin : tracklets.slice(w, w + 2)).map((t, i) => ({
          camera_id: cam.camera_id,
          window_start: start,
          window_end: start + 300,
          global_id: i === 2 ? null : t.global_id,
          tracklet_id: t.tracklet_id,
          first_seen: start + 20 + i * 47,
          frame_ref: `frame_${cam.camera_id}_${(w + i) % 6}`,
        })),
      });
    }
  }
}

const registry = {
  "reid/appearance": {
    production: "2026.10.02-osnet",
    versions: {
      "2026.10.02-osnet": { name: "osnet_x1_0 market+msmt", path: "reid/appearance/2026.10.02-osnet", status: "production", imported_at: "2026-10-02T14:20:11+00:00", framework: "onnx", metrics: { market1501: { rank1: 0.912, mAP: 0.801 }, chirla: { rank1: 0.684 } }, note: "Fine-tuned on MSMT17 and Market-1501.", gate: { passed: true, run_id: "R-0007" } },
      "2026.09.24-osnet": { name: "osnet_x1_0 market", path: "reid/appearance/2026.09.24-osnet", status: "archived", imported_at: "2026-09-24T09:02:51+00:00", framework: "onnx", metrics: { market1501: { rank1: 0.887, mAP: 0.761 } }, note: "", gate: { passed: true, run_id: "R-0004" } },
      "2026.10.04-clipreid": { name: "clip-reid vit-b16", path: "reid/appearance/2026.10.04-clipreid", status: "staged", imported_at: "2026-10-04T18:44:02+00:00", framework: "onnx", metrics: { market1501: { rank1: 0.934, mAP: 0.842 } }, note: "Awaiting gate.", gate: null },
    },
  },
  "reid/gait": {
    production: "2026.09.30-gaitgl",
    versions: {
      "2026.09.30-gaitgl": { name: "gaitgl casia-b", path: "reid/gait/2026.09.30-gaitgl", status: "production", imported_at: "2026-09-30T11:10:00+00:00", framework: "onnx", metrics: { casia_b: { nm_rank1: 0.93, cl_rank1: 0.71 } }, note: "", gate: { passed: true } },
    },
  },
  "search/text_image": {
    production: "2026.09.28-clip",
    versions: {
      "2026.09.28-clip": { name: "clip vit-b32 cuhk-pedes", path: "search/text_image/2026.09.28-clip", status: "production", imported_at: "2026-09-28T08:00:00+00:00", framework: "onnx", metrics: { cuhk_pedes: { rank1: 0.612, rank5: 0.83 } }, note: "", gate: { passed: true } },
    },
  },
  "anomaly/fall": {
    production: "2026.09.29-gbm",
    versions: {
      "2026.09.29-gbm": { name: "pose window gbm", path: "anomaly/fall/2026.09.29-gbm", status: "production", imported_at: "2026-09-29T16:30:00+00:00", framework: "sklearn", metrics: { le2i: { f1: 0.89, auc: 0.95 } }, note: "", gate: { passed: true } },
      "2026.10.03-gbm": { name: "pose window gbm v2", path: "anomaly/fall/2026.10.03-gbm", status: "rejected", imported_at: "2026-10-03T10:12:00+00:00", framework: "sklearn", metrics: { le2i: { f1: 0.83, auc: 0.93 } }, note: "Regressed on F1.", gate: { passed: false, reason: "f1 below pinned version by 0.06" } },
    },
  },
};

const evalRuns = [
  {
    run_id: "R-0008",
    ts: at(-1, 18, 50),
    module: "reid",
    component: "appearance",
    version: "2026.10.04-clipreid",
    suites: [
      { name: "reid-retrieval-market1501", module: "reid", component: "appearance", metrics: { rank1: 0.934, mAP: 0.842 }, pass_marks: { rank1: ">=0.80", mAP: ">=0.65" }, gate: true, regression: { rank1: 0.022, mAP: 0.041 }, pinned_version: "2026.10.02-osnet" },
      { name: "reid-cross-camera-chirla", module: "reid", component: "appearance", metrics: { rank1: 0.651, mAP: 0.48 }, pass_marks: { rank1: ">=0.60" }, gate: true, regression: { rank1: -0.033, mAP: -0.012 }, pinned_version: "2026.10.02-osnet" },
      { name: "reid-latency", module: "reid", component: "appearance", metrics: { ms_per_crop: 6.8 }, pass_marks: { ms_per_crop: "<=10" }, gate: false, regression: null },
    ],
  },
  {
    run_id: "R-0007",
    ts: at(-3, 14, 20),
    module: "reid",
    component: "appearance",
    version: "2026.10.02-osnet",
    suites: [
      { name: "reid-retrieval-market1501", metrics: { rank1: 0.912, mAP: 0.801 }, pass_marks: { rank1: ">=0.80", mAP: ">=0.65" }, gate: true, regression: { rank1: 0.025, mAP: 0.04 }, pinned_version: "2026.09.24-osnet" },
    ],
  },
  {
    run_id: "R-0006",
    ts: at(-2, 10, 15),
    module: "anomaly",
    component: "fall",
    version: "2026.10.03-gbm",
    suites: [{ name: "anomaly-fall-le2i", metrics: { f1: 0.83, auc: 0.93 }, pass_marks: { f1: ">=0.85", auc: ">=0.90" }, gate: true, regression: { f1: -0.06, auc: -0.02 }, pinned_version: "2026.09.29-gbm" }],
  },
];

let metrics = {
  fps: Object.fromEntries(cameras.map((c) => [c.camera_id, c.fps])),
  frames: Object.fromEntries(cameras.map((c) => [c.camera_id, 52000])),
  tier_counts: { tier1: 1842, tier2: 214, tier3: 31 },
  escalation_rate: 0.145,
  latency_ms: { detect: 18.2, track: 2.1, pose: 9.4, reid: 6.8, anomaly: 1.3, search_index: 4.2, tier2: 31.5, tier3: 4820 },
  api_cost_usd: 0.4127,
  queue: 1,
};
const started = Date.now();
let simTime = at(2, 9, 42);

function tickMetrics() {
  const fps = Object.fromEntries(Object.entries(metrics.fps).map(([k, v]) => [k, Math.max(7, Math.min(14, v + (rand() - 0.5) * 0.8))]));
  const frames = Object.fromEntries(Object.entries(metrics.frames).map(([k, v]) => [k, v + Math.round(fps[k] * 2)]));
  metrics = {
    ...metrics,
    fps,
    frames,
    tier_counts: { tier1: metrics.tier_counts.tier1 + Math.round(rand() * 3), tier2: metrics.tier_counts.tier2 + (rand() > 0.7 ? 1 : 0), tier3: metrics.tier_counts.tier3 + (rand() > 0.93 ? 1 : 0) },
    escalation_rate: Math.max(0.05, Math.min(0.3, metrics.escalation_rate + (rand() - 0.5) * 0.01)),
    api_cost_usd: metrics.api_cost_usd + (rand() > 0.8 ? 0.004 : 0),
    queue: Math.floor(rand() * 3),
  };
  simTime += 2;
}
setInterval(tickMetrics, 2000);

// HTTP helpers.
function send(res, status, body, type = "application/json") {
  const data = type === "application/json" ? JSON.stringify(body) : body;
  res.writeHead(status, { "Content-Type": type, "Cache-Control": "no-store" });
  res.end(data);
}
const notFound = (res, what) => send(res, 404, { detail: `${what} not found` });
function readBody(req) {
  return new Promise((resolve) => {
    let s = "";
    req.on("data", (c) => (s += c));
    req.on("end", () => {
      try {
        resolve(JSON.parse(s || "{}"));
      } catch {
        resolve({});
      }
    });
  });
}

function fixtureForRef(ref) {
  let m = ref.match(/^crop_(\d+)$/);
  if (m) return join(FIX, `crop_${m[1]}.jpg`);
  m = ref.match(/^frame_(cam\d)_(\d)$/);
  if (m) return join(FIX, `${m[1]}_${m[2]}.jpg`);
  return null;
}

function answerCase(question) {
  const id = `C-${200 + Math.floor(rand() * 700)}`;
  const opened = simTime;
  const q = question.toLowerCase();
  let explanation;
  let claims;
  if (q.includes("bag")) {
    explanation = [
      { text: "The bag on camera 2 was carried in by a person who matches P9 and P11 almost equally.", cites: ["C1", "C2"] },
      { text: "I cannot say who left it with confidence; an operator should review frames 14 to 18.", cites: [] },
    ];
    claims = [
      claim("C1", "Carrier matches P9 with score 0.71.", "reid.match", 0.71, "unclear", ["crop_9"], true),
      claim("C2", "Carrier matches P11 with score 0.69.", "reid.match", 0.69, "unclear", ["crop_11"], true),
    ];
  } else {
    explanation = [
      { text: "After leaving the main gate at 09:02 on Monday, P3 walked to the SEECS corridor and was seen there two minutes later.", cites: ["C1", "C2"] },
      { text: "P3 then went up the library stairs at 09:11 and reached the cafeteria at 13:05.", cites: ["C3", "C4"] },
      { text: "The same route repeated on Tuesday morning, which supports the match across days.", cites: ["C5"] },
    ];
    claims = [
      claim("C1", "P3 left cam1 at 09:02:40 on 5 Oct.", "store.tracklets", 0.98, "verified", ["crop_3", "frame_cam1_0"], true),
      claim("C2", "P3 entered cam2 at 09:04:00, a 80 second transit consistent with the corridor distance.", "reid.match", 0.88, "verified", ["frame_cam2_0"], true, ["C1"]),
      claim("C3", "P3 appeared on cam3 at 09:11.", "reid.match", 0.84, "verified", ["frame_cam3_0"], true),
      claim("C4", "P3 appeared on cam4 at 13:05 wearing the same outfit.", "reid.match", 0.79, "verified", ["frame_cam4_0"], false),
      claim("C5", "On 6 Oct, P3 followed cam1, cam2, cam3 within ten minutes.", "store.tracklets", 0.9, "verified", [], true, ["C2", "C3"]),
    ];
  }
  const c = { case_id: id, origin: "question", event_id: null, question, opened_at: opened, closed_at: opened + 7, verdict: "answer", severity: null, explanation, claims, rounds: 2, cost_usd: 0.0094, model: "claude-sonnet-4-5", guardrail_notes: [], log_head: null };
  logs[id] = makeLog(c);
  c.log_head = logs[id][logs[id].length - 1].hash;
  cases.unshift(c);
  return c;
}

function search(body) {
  const q = String(body.query ?? "").toLowerCase();
  const words = ["red", "white", "blue", "green", "yellow", "purple", "black", "orange", "grey", "maroon", "backpack", "handbag", "shirt", "trousers", "kameez", "jacket", "hoodie", "dark"];
  const terms = words.filter((w) => q.includes(w));
  const results = tracklets
    .filter((t) => (!body.camera_id || t.camera_id === body.camera_id) && (!body.ts_from || t.start_ts >= body.ts_from) && (!body.ts_to || t.start_ts <= body.ts_to))
    .map((t) => {
      const text = Object.values(t.attributes).join(" ");
      const matched = terms.filter((w) => text.includes(w));
      return { tracklet_id: t.tracklet_id, global_id: t.global_id, camera_id: t.camera_id, ts: t.start_ts, score: Math.min(0.99, 0.3 + matched.length * 0.22 + t.mean_score * 0.1), thumb_ref: t.thumb_ref, matched };
    })
    .filter((r) => terms.length === 0 || r.matched.length > 0)
    .sort((a, b) => b.score - a.score)
    .slice(0, body.k ?? 24);
  return { parsed: { colours: terms.filter((w) => !["backpack", "handbag", "shirt", "trousers", "kameez", "jacket", "hoodie"].includes(w)), items: terms.filter((w) => ["backpack", "handbag"].includes(w)), garments: terms.filter((w) => ["shirt", "trousers", "kameez", "jacket", "hoodie"].includes(w)) }, results };
}

async function api(req, res, url) {
  const p = url.pathname;
  const qp = url.searchParams;
  const limit = Number(qp.get("limit") ?? 1000);
  let m;
  if (p === "/api/health") return send(res, 200, { status: "ok", site: "NUST H-12", cameras: cameras.length, uptime_s: Math.round((Date.now() - started) / 1000) + 5400, running: true, sim_time: simTime });
  if (p === "/api/cameras") return send(res, 200, cameras.map((c) => ({ ...c, fps: metrics.fps[c.camera_id], frames: metrics.frames[c.camera_id] })));
  if (p === "/api/events") {
    let list = [...events].sort((a, b) => b.ts_start - a.ts_start);
    if (qp.get("status")) list = list.filter((e) => e.status === qp.get("status"));
    if (qp.get("camera_id")) list = list.filter((e) => e.camera_id === qp.get("camera_id"));
    return send(res, 200, list.slice(0, limit));
  }
  if ((m = p.match(/^\/api\/events\/([^/]+)\/ack$/)) && req.method === "POST") {
    const e = events.find((x) => x.event_id === decodeURIComponent(m[1]));
    if (!e) return notFound(res, "Event");
    const body = await readBody(req);
    e.payload = { ...e.payload, acked_by: body.operator ?? "operator", acked_at: simTime };
    broadcast("event_update", e);
    return send(res, 200, e);
  }
  if ((m = p.match(/^\/api\/events\/([^/]+)$/))) {
    const e = events.find((x) => x.event_id === decodeURIComponent(m[1]));
    return e ? send(res, 200, e) : notFound(res, "Event");
  }
  if (p === "/api/cases") return send(res, 200, cases.slice(0, limit));
  if ((m = p.match(/^\/api\/cases\/([^/]+)\/correct$/)) && req.method === "POST") {
    const c = cases.find((x) => x.case_id === decodeURIComponent(m[1]));
    if (!c) return notFound(res, "Case");
    const body = await readBody(req);
    const corr = { correction_id: `K-${Math.floor(rand() * 9000) + 1000}`, target: c.case_id, field: "verdict", old: c.verdict, new: body.verdict, operator: body.operator ?? "operator", ts: simTime, note: body.note ?? "" };
    return send(res, 200, corr);
  }
  if ((m = p.match(/^\/api\/cases\/([^/]+)\/replay$/))) {
    const c = cases.find((x) => x.case_id === decodeURIComponent(m[1]));
    if (!c) return notFound(res, "Case");
    return send(res, 200, { ok: true, original_verdict: c.verdict, replayed_verdict: c.verdict, records_checked: logs[c.case_id]?.length ?? 0 });
  }
  if ((m = p.match(/^\/api\/cases\/([^/]+)$/))) {
    const c = cases.find((x) => x.case_id === decodeURIComponent(m[1]));
    return c ? send(res, 200, { case: c, log: logs[c.case_id] ?? [] }) : notFound(res, "Case");
  }
  if (p === "/api/ask" && req.method === "POST") {
    const body = await readBody(req);
    await new Promise((r) => setTimeout(r, 900));
    const c = answerCase(String(body.question ?? ""));
    broadcast("case", c);
    return send(res, 200, c);
  }
  if (p === "/api/identities") return send(res, 200, identities.slice(0, limit));
  if ((m = p.match(/^\/api\/identities\/([^/]+)$/))) {
    const gid = decodeURIComponent(m[1]);
    const identity = identities.find((i) => i.global_id === gid);
    return identity ? send(res, 200, { identity, trajectory: tracklets.filter((t) => t.global_id === gid) }) : notFound(res, "Identity");
  }
  if (p === "/api/tracklets") {
    let list = tracklets;
    if (qp.get("camera_id")) list = list.filter((t) => t.camera_id === qp.get("camera_id"));
    if (qp.get("global_id")) list = list.filter((t) => t.global_id === qp.get("global_id"));
    return send(res, 200, list.slice(0, limit));
  }
  if (p === "/api/search" && req.method === "POST") return send(res, 200, search(await readBody(req)));
  if (p === "/api/activity") {
    let list = activity;
    if (qp.get("camera_id")) list = list.filter((a) => a.camera_id === qp.get("camera_id"));
    return send(res, 200, list.slice(0, limit));
  }
  if ((m = p.match(/^\/api\/evidence\/(.+)$/))) {
    const f = fixtureForRef(decodeURIComponent(m[1]));
    if (!f || !existsSync(f)) return notFound(res, "Evidence");
    return send(res, 200, readFileSync(f), "image/jpeg");
  }
  if ((m = p.match(/^\/api\/snapshot\/([^/]+)$/))) {
    const f = join(FIX, `${decodeURIComponent(m[1])}_0.jpg`);
    return existsSync(f) ? send(res, 200, readFileSync(f), "image/jpeg") : notFound(res, "Camera");
  }
  if ((m = p.match(/^\/api\/stream\/([^/]+)$/))) return stream(req, res, decodeURIComponent(m[1]));
  if (p === "/api/registry") return send(res, 200, registry);
  if (p === "/api/eval/runs") return send(res, 200, evalRuns);
  if ((m = p.match(/^\/api\/eval\/runs\/([^/]+)$/))) {
    const r = evalRuns.find((x) => x.run_id === decodeURIComponent(m[1]));
    return r ? send(res, 200, r) : notFound(res, "Run");
  }
  if (p === "/api/log/verify") return send(res, 200, { ok: true, records: 18342 + Math.round((Date.now() - started) / 500), broken_at: null });
  if (p === "/api/metrics/live") return send(res, 200, metrics);
  return notFound(res, "Endpoint");
}

function stream(req, res, cam) {
  const frames = [0, 1, 2, 3, 4, 5].map((k) => join(FIX, `${cam}_${k}.jpg`)).filter(existsSync).map((f) => readFileSync(f));
  if (frames.length === 0) return notFound(res, "Camera");
  res.writeHead(200, { "Content-Type": "multipart/x-mixed-replace; boundary=frame", "Cache-Control": "no-store", Connection: "close" });
  let k = 0;
  const push = () => {
    const f = frames[k++ % frames.length];
    res.write(`--frame\r\nContent-Type: image/jpeg\r\nContent-Length: ${f.length}\r\n\r\n`);
    res.write(f);
    res.write("\r\n");
  };
  push();
  const id = setInterval(push, 400);
  req.on("close", () => clearInterval(id));
}

const MIME = { ".html": "text/html", ".js": "text/javascript", ".css": "text/css", ".svg": "image/svg+xml", ".woff2": "font/woff2", ".woff": "font/woff", ".json": "application/json" };
function staticFile(res, path) {
  if (!existsSync(DIST)) return send(res, 404, "No build found. Run npm run build, or use npm run dev on port 5173.", "text/plain");
  let f = join(DIST, path);
  if (!f.startsWith(DIST) || !existsSync(f) || statSync(f).isDirectory()) f = join(DIST, "index.html");
  send(res, 200, readFileSync(f), MIME[extname(f)] ?? "application/octet-stream");
}

const server = createServer((req, res) => {
  const url = new URL(req.url, "http://localhost");
  if (url.pathname.startsWith("/api/")) {
    api(req, res, url).catch((e) => send(res, 500, { detail: String(e) }));
  } else if (url.pathname === "/metrics") {
    send(res, 200, `parallax_api_cost_usd ${metrics.api_cost_usd}\nparallax_escalation_rate ${metrics.escalation_rate}\n`, "text/plain");
  } else {
    staticFile(res, url.pathname);
  }
});

// Minimal WebSocket server: handshake plus unmasked text frames from server to client.
const clients = new Set();
server.on("upgrade", (req, socket) => {
  if (!req.url.startsWith("/ws")) return socket.destroy();
  const key = req.headers["sec-websocket-key"];
  const accept = createHash("sha1").update(key + "258EAFA5-E914-47DA-95CA-C5AB0DC85B11").digest("base64");
  socket.write(`HTTP/1.1 101 Switching Protocols\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Accept: ${accept}\r\n\r\n`);
  clients.add(socket);
  socket.on("data", (buf) => {
    if ((buf[0] & 0x0f) === 0x8) socket.end();
  });
  socket.on("close", () => clients.delete(socket));
  socket.on("error", () => clients.delete(socket));
});

function frame(text) {
  const payload = Buffer.from(text);
  const n = payload.length;
  const head = n < 126 ? Buffer.from([0x81, n]) : n < 65536 ? Buffer.from([0x81, 126, n >> 8, n & 255]) : Buffer.concat([Buffer.from([0x81, 127, 0, 0, 0, 0]), Buffer.from([(n >>> 24) & 255, (n >>> 16) & 255, (n >>> 8) & 255, n & 255])]);
  return Buffer.concat([head, payload]);
}
function broadcast(topic, data) {
  const f = frame(JSON.stringify({ topic, data }));
  for (const s of clients) s.write(f);
}

const LIVE = {
  cam1: [["P3", "known", false], ["P7", "unknown", true]],
  cam2: [["P3", "known", false], ["P1", "known", false], ["P9", "ambiguous", true], [null, null, false]],
  cam3: [["P5", "known", false]],
  cam4: [["P2", "known", false], ["P4", "known", false], ["P10", "unknown", true]],
};
let frameIdx = 15000;
setInterval(() => {
  frameIdx += 6;
  for (const [cam, people] of Object.entries(LIVE)) {
    broadcast("tracks", {
      camera_id: cam,
      ts: simTime,
      frame_idx: frameIdx,
      tracks: people.map(([gid, verdict, tentative], i) => ({ local_track_id: 300 + i, bbox: [100 + i * 120, 80, 180 + i * 120, 320], global_id: gid, label: gid ?? "person", verdict, tentative })),
    });
  }
}, 500);
setInterval(() => broadcast("metrics", metrics), 2000);

const liveKinds = [
  ["loitering", "medium", "cam1"],
  ["running", "low", "cam2"],
  ["fall", "high", "cam3"],
  ["crowding", "medium", "cam4"],
];
let liveN = 0;
setInterval(() => {
  const [kind, severity, cam] = liveKinds[liveN++ % liveKinds.length];
  const e = { ...events[3], event_id: `E-${2100 + liveN}`, kind, severity, camera_id: cam, ts_start: simTime, ts_end: simTime + 5, status: "flagged", tier: 1, payload: { location: cameras.find((c) => c.camera_id === cam).location }, evidence_refs: [`frame_${cam}_${liveN % 6}`] };
  events.unshift(e);
  broadcast("event", e);
  if (severity === "high") broadcast("alert", { event_id: e.event_id, kind, severity, camera_id: cam, location: e.payload.location, ts: e.ts_start });
}, 20000);

server.listen(PORT, () => console.log(`Mock Parallax backend on http://localhost:${PORT}`));
