// Typed client for the Parallax HTTP API (docs/CONTRACTS.md, section 5).
// Times are unix seconds throughout.

export type Severity = "info" | "low" | "medium" | "high" | "critical";
export type EventStatus =
  | "flagged"
  | "confirmed"
  | "closed_normal"
  | "escalated"
  | "resolved"
  | "insufficient"
  | "unknown_kind";
export type Verdict = "normal" | "abnormal" | "insufficient" | "unknown_kind" | "answer";
export type IdentityVerdictKind = "known" | "unknown" | "ambiguous";
export type ClaimStatus = "candidate" | "verified" | "rejected" | "unclear";

export interface Health {
  status: string;
  site: string;
  cameras: number;
  uptime_s: number;
  running: boolean;
  finished?: boolean;
  sim_time: number | null;
  /** The site's IANA time zone; footage times are shown in it. */
  timezone?: string;
  standins?: { key: string; what: string; fix: string }[];
  strict_models?: boolean;
}

export interface CameraInfo {
  camera_id: string;
  name: string;
  location: string;
  site: string;
  fps: number;
  frames: number;
  running: boolean;
  // Footage time and frame number of the newest frame the server processed on this camera.
  frame_ts?: number | null;
  frame_idx?: number | null;
  mode?: "replay" | "realtime";
  // Present only when the site has a timetable. The session follows the footage clock.
  room?: string | null;
  room_kind?: "classroom" | "corridor" | "entrance" | null;
  session?: TimetableSlot | null;
}

export interface TimetableSlot {
  room: string;
  weekday: string;
  start: string;
  end: string;
  section: string;
  course_code: string;
  course_title: string;
  teacher?: string;
  semester?: string;
  valid_from?: string | null;
  valid_to?: string | null;
  label: string;
}

export interface ParallaxEvent {
  event_id: string;
  kind: string;
  camera_id: string;
  ts_start: number;
  ts_end: number;
  frame_idx: number;
  tracklet_ids: string[];
  object_track_ids: number[];
  score: number;
  severity: Severity;
  tier: number;
  status: EventStatus;
  source_module: string;
  evidence_refs: string[];
  payload: Record<string, unknown> & { case_id?: string; acked_by?: string; location?: string };
}

export interface Claim {
  claim_id: string;
  text: string;
  source: string;
  direct_data: boolean;
  confidence: number;
  evidence_refs: string[];
  status: ClaimStatus;
  supports: string[];
  /** What the claim is about, such as trajectory:P3; claims on one topic are checked against each other. */
  topic?: string;
  /** Structured data behind the claim's text, for a chart or timeline instead of dense prose. */
  detail?: Record<string, unknown>;
}

export interface Sighting {
  tracklet_id: string;
  camera_id: string;
  start_ts: number;
  end_ts: number;
}

// One explanation sentence. The backend sends `text` and `claim_ids`.
// `cites`, `claims` and `citations` are accepted as aliases.
export interface ExplanationSentence {
  text: string;
  claim_ids?: string[];
  cites?: string[];
  claims?: string[];
  citations?: string[];
  [key: string]: unknown;
}

export interface Case {
  case_id: string;
  origin: string;
  event_id: string | null;
  question: string | null;
  opened_at: number;
  closed_at: number | null;
  verdict: Verdict | null;
  severity: Severity | null;
  explanation: ExplanationSentence[];
  claims: Claim[];
  rounds: number;
  cost_usd: number;
  model: string;
  guardrail_notes: string[];
  log_head: string | null;
}

// Record of the hash-chained event log (parallax/core/eventlog.py).
export interface LogRecord {
  seq: number;
  ts: number;
  kind: string;
  actor: string;
  case_id: string | null;
  payload: Record<string, unknown>;
  prev: string;
  hash: string;
}

export interface CaseDetail {
  case: Case;
  log: LogRecord[];
}

export interface Correction {
  correction_id: string;
  target: string;
  field: string;
  old: unknown;
  new: unknown;
  operator: string;
  ts: number;
  note: string;
}

export interface ReplayResult {
  ok: boolean;
  original_verdict: Verdict | null;
  replayed_verdict: Verdict | null;
  records_checked: number;
}

export interface IdentitySummary {
  global_id: string;
  /** A teacher's name linked to this id from the timetable and the teacher role labels (DEC-13). */
  name?: string | null;
  provisional: boolean;
  sightings: number;
  /** Visits (contiguous presence), not raw tracklet count: a long stay cut into several tracklets is one visit. */
  visits: number;
  cameras: string[];
  first_seen: number;
  last_seen: number;
  thumb_ref: string | null;
  outfits?: number | unknown[];
  days: number | string[];
  /** Present only when the id asked for was merged into this one; it is the id that was asked for. */
  merged_from?: string;
}

export interface Tracklet {
  tracklet_id: string;
  camera_id: string;
  local_track_id: number;
  start_ts: number;
  end_ts: number;
  n_frames: number;
  n_kept_crops: number;
  mean_score: number;
  visibility: number;
  walking_frames: number;
  global_id: string | null;
  verdict: IdentityVerdictKind | null;
  thumb_ref: string | null;
  gt_identity?: string | null;
  attributes: Record<string, unknown>;
}

export interface TeacherLink {
  id: string;
  global_id: string;
  name: string;
  status: "inferred" | "confirmed" | "rejected";
  teacher_labels: number;
  classes: { class: string; room: string; start: number; end: number; teacher_labels: number; of: number }[];
  source: string;
}

export interface IdentityDetail {
  identity: IdentitySummary;
  trajectory: Tracklet[];
  name_links?: TeacherLink[];
}

export interface SearchRequest {
  query: string;
  camera_id?: string;
  ts_from?: number;
  ts_to?: number;
  k?: number;
}

export interface SearchHit {
  tracklet_id: string;
  global_id: string | null;
  camera_id: string;
  ts: number;
  score: number;
  thumb_ref: string | null;
  matched: string[] | Record<string, unknown>;
  name?: string;
  name_status?: string;
}

export interface SearchResponse {
  parsed: Record<string, unknown> | string | null;
  results: SearchHit[];
  name_match?: { teachers: string[]; note: string | null };
}

export interface ImageSearchHit {
  tracklet_id: string;
  score: number;
  camera_id: string;
  ts: number;
  end_ts: number | null;
  thumb_ref: string | null;
  clip_url: string;
  module2_verdict: IdentityVerdictKind | null;
  module2_id: string | null;
}

export interface ImageSearchResponse {
  results: ImageSearchHit[];
  searched_tracklets: number;
  faces_masked: boolean;
  logged: boolean;
  score_meaning: string;
  embedder: string;
}

export interface ImageSearchRequest {
  photo: File;
  reason: string;
  ts_from: number;
  ts_to: number;
  camera_ids: string[];
  mask_faces?: boolean;
}

export interface ActivityEntry {
  camera_id: string;
  window_start: number;
  window_end: number;
  global_id: string | null;
  tracklet_id: string;
  first_seen: number;
  frame_ref: string | null;
}

export interface ActivitySummary {
  camera_id: string;
  window_start: number;
  window_end: number;
  persons: number;
  events: number;
  text: string;
  detail_hash: string;
  entries: ActivityEntry[];
}

export type RegistryStatus = "staged" | "production" | "rejected" | "archived";

export interface RegistryVersion {
  name: string;
  path: string;
  status: RegistryStatus;
  imported_at: string;
  framework: string;
  metrics: Record<string, unknown>;
  note: string;
  gate: Record<string, unknown> | null;
}

// Registry.list() from parallax/core/bundle.py, keyed by "module/component".
export type RegistryIndex = Record<string, { production: string | null; versions: Record<string, RegistryVersion> }>;

export interface EvalSuiteResult {
  name: string;
  module?: string;
  component?: string;
  metrics: Record<string, number>;
  pass_marks?: Record<string, string>;
  pass_mark_reasons?: Record<string, string>;
  passed?: boolean;
  gate?: boolean;
  regression?: Record<string, number> | null;
  pinned_version?: string | null;
  [key: string]: unknown;
}

export interface EvalRun {
  run_id: string;
  ts?: number;
  created_at?: number | string;
  bundle?: string | null;
  module?: string;
  component?: string;
  version?: string | null;
  passed?: boolean;
  suites: EvalSuiteResult[] | Record<string, EvalSuiteResult>;
  [key: string]: unknown;
}

export interface AttireProportion {
  value: number | null;
  low: number | null;
  high: number | null;
  k: number;
  n: number;
}

export interface AttireMean {
  value: number | null;
  low: number | null;
  high: number | null;
  n: number;
}

export interface AttireChannel {
  availability: number;
  mean_score: number | null;
  usable: number;
}

export interface AttireStratum {
  tracklets: number;
  abstention_rate: AttireProportion;
  ambiguous_rate: AttireProportion;
  known_share: AttireProportion;
  unknown_share: AttireProportion;
  mean_reliability: AttireMean;
  new_provisional_ids_per_hour: number | null;
  gold_tracklets: number;
  accuracy: AttireProportion;
  wrong_id_rate: AttireProportion;
  channels: { appearance: AttireChannel; gait: AttireChannel; routes: Record<string, number>; weakest: string | null };
}

export interface AttireDifference {
  diff: number;
  low: number;
  high: number;
  significant: boolean;
}

export interface AttireScope {
  strata: Record<"concealing" | "open" | "unknown", AttireStratum>;
  unknown_tag_share: number | null;
  labelled_tracklets: number;
  concealing_minus_open: Record<string, AttireDifference | null>;
  weakest_channel: Record<string, string | null>;
}

export interface AttireReport {
  report_id: string;
  ts: number;
  window: { from: number; to: number; hours: number; tracklets: number };
  in_window: AttireScope;
  cumulative: AttireScope;
  limit_note: string;
}

export interface AttireAnalysis {
  interval_minutes: number;
  limit_note: string;
  reports: AttireReport[];
}

export interface LogVerify {
  ok: boolean;
  records: number;
  broken_at: number | null;
}

export interface LiveMetrics {
  fps: Record<string, number>;
  frames: Record<string, number> | number;
  tier_counts: Record<string, number>;
  escalation_rate: number;
  latency_ms: Record<string, number>;
  api_cost_usd: number;
  queue: number | Record<string, number>;
}

// The site as the 3D view draws it (GET /api/spatial/layout). Metres; x east, z south; a camera
// looks along (-sin yaw, 0, -cos yaw).
export interface LayoutCamera {
  camera_id: string;
  name: string;
  x: number;
  z: number;
  height_m: number;
  yaw_rad: number;
  /** False for a camera the floor plan places but the site does not stream. */
  on_site?: boolean;
}

export interface SitePlan {
  floors: { kind: "grass" | "hall" | string; x0: number; z0: number; x1: number; z1: number }[];
  walls: { x1: number; z1: number; x2: number; z2: number; gaps?: [number, number][] }[];
  rooms: { name: string; x0: number; z0: number; x1: number; z1: number; front: "n" | "s"; rows: number; cols: number }[];
  labels: { text: string; x: number; z: number }[];
}

export interface SiteLayout {
  site_id: string;
  kind: "krtd" | "plan";
  units: "m";
  cameras: LayoutCamera[];
  plan: SitePlan | null;
  without_position: string[];
  source: string;
  /** The site's buildings as a GLB in the scene frame, with the height shift that puts its ground at zero. */
  mesh?: { url: string; y_offset_m: number; credit: string | null } | null;
  /** Why a configured buildings file is not offered, such as not downloaded yet. */
  mesh_note?: string | null;
}

// One identity's path across cameras (GET /api/identities/{gid}/path). A sighting on a camera with a
// KRTD model carries its ground path in metres east and north of the site origin; others carry null.
export interface GroundPoint {
  ts: number;
  east: number;
  north: number;
  lat?: number;
  lon?: number;
}

export interface PathSegment {
  tracklet_id: string;
  camera_id: string;
  start_ts: number;
  end_ts: number;
  verdict?: string | null;
  clip: string;
  ground_path: GroundPoint[] | null;
}

export interface PathMove {
  from_camera: string;
  to_camera: string;
  left_ts: number;
  arrived_ts: number;
  transit_s: number;
}

export interface IdentityPath {
  global_id: string;
  site_id: string;
  segments: PathSegment[];
  moves: PathMove[];
  cameras: string[];
  ground_segments: number;
  ground_note: string | null;
  source: string;
}

export class ApiError extends Error {
  status: number;
  constructor(status: number, message: string) {
    super(message);
    this.status = status;
  }
}

// The session token from sign in, kept for this browser tab only (sessionStorage).
const TOKEN_KEY = "parallax-session";

export function sessionToken(): string | null {
  try {
    return sessionStorage.getItem(TOKEN_KEY);
  } catch {
    return null;
  }
}

export function setSessionToken(token: string | null): void {
  try {
    if (token) sessionStorage.setItem(TOKEN_KEY, token);
    else sessionStorage.removeItem(TOKEN_KEY);
  } catch {
    // Storage blocked: the session lasts until the page reloads.
  }
}

/** A binary file from the API (a site's buildings GLB), with the session token and the active site. */
export async function requestBuffer(path: string): Promise<ArrayBuffer> {
  const token = sessionToken();
  let res: Response;
  try {
    res = await fetch(withSite(path), { headers: token ? { Authorization: `Bearer ${token}` } : {} });
  } catch {
    throw new ApiError(0, "The Parallax server is not reachable. Check that the backend is running on port 8000.");
  }
  if (!res.ok) throw new ApiError(res.status, `${res.status} ${res.statusText}`.trim());
  return res.arrayBuffer();
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  let res: Response;
  const token = sessionToken();
  try {
    res = await fetch(withSite(path), {
      ...init,
      headers: {
        Accept: "application/json",
        ...(init?.body && !(init.body instanceof FormData) ? { "Content-Type": "application/json" } : {}),
        ...(token ? { Authorization: `Bearer ${token}` } : {}),
        ...init?.headers,
      },
    });
  } catch {
    throw new ApiError(0, "The Parallax server is not reachable. Check that the backend is running on port 8000.");
  }
  if (!res.ok) {
    let detail: string | null = null;
    try {
      const body = await res.json();
      if (body && typeof body.detail === "string") detail = body.detail;
    } catch {
      // The body was not JSON, which usually means a proxy answered instead of the backend.
    }
    if (!detail && [500, 502, 503, 504].includes(res.status)) {
      throw new ApiError(res.status, "The Parallax server did not respond. Check that the backend is running on port 8000, then retry.");
    }
    throw new ApiError(res.status, `${res.status} ${detail ?? res.statusText}`.trim());
  }
  const text = await res.text();
  if (!text) return undefined as T;
  try {
    return JSON.parse(text) as T;
  } catch {
    throw new ApiError(res.status, "The server returned a response that is not JSON. Is the backend running behind /api?");
  }
}

function qs(params: Record<string, string | number | undefined | null>): string {
  const p = new URLSearchParams();
  for (const [k, v] of Object.entries(params)) {
    if (v !== undefined && v !== null && v !== "") p.set(k, String(v));
  }
  const s = p.toString();
  return s ? `?${s}` : "";
}

const post = (body: unknown): RequestInit => ({ method: "POST", body: JSON.stringify(body) });

export interface TrainedModel {
  key: string;
  version: string;
  name?: string;
  status?: string;
  production: boolean;
  imported_at?: string;
  framework?: string;
  note?: string;
  metrics: Record<string, unknown>;
  calibration: Record<string, number | string | boolean>;
  training: { notebook?: string; platform?: string; run_id?: string; epochs?: number; datasets: string[] };
  licence: Record<string, string>;
}

/** Columns of a results table to draw as points: x against y, with an optional interval and a marked row. */
export interface ResultChart {
  x: string;
  y: string;
  /** A column holding "low to high", drawn as a vertical bar on each point. */
  interval?: string;
  /** A column whose non-empty value marks the chosen row. */
  mark?: string;
}

export interface ResultTable {
  title?: string;
  columns: string[];
  rows: (string | number | null)[][];
  chart?: ResultChart;
}

export interface ResultReport {
  file: string;
  title: string;
  module?: string;
  description?: string;
  source?: string;
  tables?: ResultTable[];
  /** Sentences that limit how the numbers may be read, such as a check that could not be made. */
  notes?: string[];
}

export interface TrainingResults {
  models: TrainedModel[];
  reports: ResultReport[];
}

export interface EvalSuiteInfo {
  name: string;
  description?: string;
  module?: string;
  component?: string | null;
  gate?: boolean;
  tags?: string[];
  metrics?: string[];
  pass_marks?: Record<string, string>;
  pass_mark_reasons?: Record<string, string>;
}

export interface EvalJob {
  job_id: string;
  kind: "eval" | "gate";
  label: string;
  status: "running" | "done" | "error";
  started: number;
  finished?: number;
  error?: string | null;
  result?: {
    run_id?: string;
    status?: string;
    promoted?: boolean;
    reasons?: string[];
    summary?: { status: string; pass: number; fail: number; skipped: number; error: number };
  } | null;
}
// The site this tab works on. One server can hold several sites; every API call names the chosen
// one with ?site=, and a cookie carries it for plain links to images, clips and frames. With no
// choice yet the server answers for its first site.
const SITE_KEY = "parallax-site";
const SITE_COOKIE = "parallax_site";

function readSite(): string | null {
  try {
    return localStorage.getItem(SITE_KEY);
  } catch {
    return null;
  }
}

let chosenSite: string | null = readSite();

function writeSiteCookie(site: string | null): void {
  if (typeof document === "undefined") return;
  document.cookie = site
    ? `${SITE_COOKIE}=${encodeURIComponent(site)}; path=/; SameSite=Strict`
    : `${SITE_COOKIE}=; path=/; max-age=0; SameSite=Strict`;
}
writeSiteCookie(chosenSite);

export function currentSite(): string | null {
  return chosenSite;
}

export function setCurrentSite(site: string | null): void {
  chosenSite = site;
  try {
    if (site) localStorage.setItem(SITE_KEY, site);
    else localStorage.removeItem(SITE_KEY);
  } catch {
    // Storage blocked: the choice lasts until the page reloads.
  }
  writeSiteCookie(site);
}

// A page address that names a site (?site=chirla_b), as the server suggests at startup and as a
// shared link carries, chooses that site for the tab, the same as switching to it in the app.
export function adoptSiteFromAddress(search: string): void {
  const named = new URLSearchParams(search).get("site");
  if (named && named !== chosenSite) setCurrentSite(named);
}
if (typeof window !== "undefined") adoptSiteFromAddress(window.location.search);

/** The path with ?site= added for API calls, unless it already names one. */
export function withSite(path: string): string {
  if (!chosenSite || !(path.startsWith("/api/") || path.startsWith("/ws")) || path.startsWith("/api/sites") || /[?&]site=/.test(path)) return path;
  return `${path}${path.includes("?") ? "&" : "?"}site=${encodeURIComponent(chosenSite)}`;
}

const enc = encodeURIComponent;

export const OPERATOR = "operator";

export interface Session {
  pseudonym: string;
  /** Roles on the current site, as the server computed them. */
  roles: string[];
  /** Every role of the account, by site id; "*" means every site. */
  site_roles?: Record<string, string[]>;
  site?: string;
}

export interface SiteInfo {
  site_id: string;
  data_class: "campus" | "public";
  cameras: number;
  timezone?: string;
  roles: string[];
  home: boolean;
}

export interface ReviewItem {
  item_id: string;
  task: string;
  view: "identity_pair" | "attribute" | "event_clip" | "description" | "cvat";
  unit: { kind: string; refs: Record<string, unknown>[] };
  label_space: string[];
  evidence: Record<string, unknown>;
  scene: { camera_id?: string; hour?: number | null; location?: string };
  media: { kind: string; url: string; track?: number }[];
  position: number;
  completed: number;
  total: number;
  study_id: string;
  proposal?: { label: string; reason: string; confidence: number };
  /** What the system decided for each tracklet. Only sent when the proposal is shown too. */
  system_labels?: { track: number; id: string | null; verdict: string | null }[];
  judge?: { verdict: string; reason: string };
}

export interface Disagreement {
  item_id: string;
  labels: string[];
  reason?: "unsure" | "disagreement";
  view: ReviewItem["view"];
  task: string;
  label_space: string[];
  evidence: Record<string, unknown>;
  scene: ReviewItem["scene"];
  media: ReviewItem["media"];
}

export interface StudySummary {
  study_id: string;
  tasks: string[];
  items: number;
  done?: number;
}

const json = (body: unknown): RequestInit => ({ method: "POST", body: JSON.stringify(body) });

/** The analytics a site offers (GET /api/analytics). Times are footage seconds. */
export interface AnalyticsCatalogue {
  site_id: string;
  data_from: number | null;
  data_to: number | null;
  has_truth: boolean;
  has_timetable: boolean;
  /** The site's records are invented (parallax demo classes), so nothing on it is a result. */
  synthetic?: boolean;
  analytics: { name: string; set: "public" | "campus"; title: string; unit: string; source: string; ground_truth: string; needs_timetable?: boolean }[];
}

/** The frame every analytic result shares: what it is, over which range, and where it comes from. */
export interface AnalyticFrame<R> {
  analytic: string;
  title: string;
  unit: string;
  site_id: string;
  ts_from: number | null;
  ts_to: number | null;
  source: string;
  ground_truth: string;
  rows: R[];
}

export interface OccupancyBin {
  camera_id: string;
  bin_start: number;
  bin_end: number;
  people: number;
}

export interface Occupancy extends AnalyticFrame<OccupancyBin> {
  bin_seconds: number;
  peak_per_camera: OccupancyBin[];
  peak_hours: { hour: number; people: number }[];
  hours: { hour: number; people: number }[];
  truth_check: {
    clips: { clip: string; camera_id: string; labelled_lower_bound: number; measured_people: number; below_lower_bound: boolean }[];
    clips_checked: number;
    clips_below_lower_bound: number;
    clips_not_replayed?: number;
    note: string;
  } | null;
}

export type Flows = AnalyticFrame<{ from_camera: string; to_camera: string; moves: number; people: number; median_transit_s: number; min_transit_s: number }> & {
  identities: number;
};

export type Dwell = AnalyticFrame<{ zone: string; cameras: string[]; visits: number; mean_s: number; median_s: number; p90_s: number; max_s: number }> & {
  visit_gap_seconds: number;
  zones_from: string;
};

export type ActivityCounts = AnalyticFrame<{ camera_id: string; kind: string; count: number }> & {
  labelled: { camera_id: string; activity: string; count: number }[] | null;
  matched_note: string | null;
};

export interface RateRow {
  camera_id?: string;
  known: number;
  unknown: number;
  ambiguous: number;
  undecided: number;
  unknown_rate: number | null;
  unknown_rate_note: string | null;
}

export type UnknownRate = AnalyticFrame<RateRow> & { site: RateRow };

export type CameraHealth = AnalyticFrame<{
  camera_id: string;
  recordings: number;
  observed_s: number;
  windows: number;
  feeds_dropped: number;
  health_alerts: Record<string, number>;
}> & { window_seconds: number };

export interface AnalyticsQuery {
  ts_from?: number;
  ts_to?: number;
  camera_id?: string;
  bin_s?: number;
  section?: string;
  room?: string;
}

/** One timetabled class on one date, as every class based analytic names it. */
export interface ClassKey {
  class: string;
  room: string;
  section: string;
  course_code: string;
  course_title?: string;
  teacher?: string;
  semester?: string;
  start: number;
  end: number;
  cameras: string[];
}

export type CampusFrame<R> = AnalyticFrame<R> & { set: "campus"; rows_note?: string | null };
export type Attendance = CampusFrame<ClassKey & { present: number; brief_ids?: number; unidentified_fragments?: number; peak_visible: number; observed: boolean }> & { bin_seconds?: number };
export type Punctuality = CampusFrame<ClassKey & {
  present: number; late: string[]; early_exit: string[]; late_share: number | null; early_exit_share: number | null;
  late_ready: boolean; early_exit_ready: boolean;
}> & {
  late_after_seconds?: number;
  early_exit_seconds?: number;
};
export type PhonesHeadsDown = CampusFrame<
  ClassKey & { series: { bin_start: number; visible: number; phones: number; heads_down: number }[]; phone_share: number | null; heads_down_share: number | null }
> & { bin_seconds?: number };
export type TeacherActivity = CampusFrame<ClassKey & { samples: number; shares: Record<string, number>; shares_note: string | null }>;
export type ObjectShare = CampusFrame<ClassKey & { students: number; laptop_share: number | null; bag_share: number | null }>;
export type ActivityMix = CampusFrame<{ person: string; samples: number; shares: Record<string, number> }>;
export type RoomState = CampusFrame<{
  camera_id: string;
  segments: { room_state: string; start: number; end: number }[];
  seconds: Record<string, number>;
  agrees_with_timetable: number | null;
  agrees_note: string | null;
}>;
export type CorridorFlows = CampusFrame<{ camera_id: string; bin_start: number; in: number; out: number }> & { cameras?: string[]; bin_seconds?: number };
export type UnusualEvents = CampusFrame<{ camera_id: string; week: string; events: Record<string, number>; notable: Record<string, number>; total: number }>;

export interface TimetableOverview {
  configured: boolean;
  error?: string | null;
  timezone?: string;
  sections?: string[];
  rooms?: string[];
  cameras?: Record<string, string>;
}

/** A frozen label release (Phase A P4) and the registered models trained on it. */
export interface LabelRelease {
  release_id: string;
  name: string;
  purpose: string;
  working: boolean;
  counts: { admitted?: number; refused?: number; unavailable?: number; clips?: number; splits?: Record<string, number>; proposals?: Record<string, number> };
  allows_public_release: boolean | null;
  manifest: string | null;
  dir: string | null;
  stages: string[];
  models: { key: string; version: string; name: string | null; production: boolean }[];
  models_note: string | null;
  datasheet?: Record<string, unknown> | null;
}

/** One label type measured against public truth (results/annotation_engine.json). */
export interface EngineTask {
  task: string;
  dataset?: string;
  proposer?: string;
  judge?: string;
  items_with_gold?: number;
  proposer_accuracy?: number;
  proposer_accuracy_committed?: number;
  proposer_abstain_rate?: number;
  judge_accuracy?: number;
  judge_false_accept_rate?: number;
  judge_unsure_rate?: number;
  auto_accepted?: number;
  auto_accepted_wrong?: number;
  final_gold_accuracy?: number;
  final_kappa?: number;
  median_seconds?: number;
  simulated_review?: { note?: string } | boolean | null;
  generated_at?: string;
}

export interface EngineJudge {
  task: string;
  dataset?: string;
  items?: number;
  agreement?: number;
  false_accept_rate?: number;
  false_reject_rate?: number;
  threshold?: number;
  auto_accept_allowed?: boolean;
  reason?: string;
  note?: string;
  judges?: string[];
  by_confidence?: { confidence: string; items: number; agreement: number; false_accept_rate: number; false_reject_rate: number }[];
}

export interface LabelQuality {
  file: string;
  engine: { title?: string; description?: string; tasks?: Record<string, EngineTask>; judges?: Record<string, EngineJudge>; findings?: Record<string, { diagnosis?: string; note?: string; items?: number }> } | null;
  engine_note: string | null;
  retraining: Record<string, unknown>[];
  retraining_note: string | null;
}

export type RuleKind = "anomaly" | "identity" | "movement" | "analytics" | "health";

export interface Recipient {
  pseudonym?: string | null;
  role?: string | null;
  channels: ("web" | "push")[];
  min_severity: Severity;
}

/** A per site alert rule (store kind alert_rule). The condition's fields depend on the kind. */
export interface AlertRule {
  rule_id: string;
  name: string;
  kind: RuleKind;
  condition: Record<string, unknown>;
  severity: Severity;
  cooldown_s: number;
  recipients: Recipient[];
  enabled: boolean;
  updated_by: string;
  updated_at: number;
}

export type AlertState = "raised" | "acknowledged" | "resolved" | "false_alarm";

/** One alert of the engine (store kind alert). ts is footage time; the history's times are wall clock. */
export interface SiteAlert {
  alert_id: string;
  rule_id: string;
  rule_name: string;
  kind: RuleKind;
  severity: Severity;
  camera_id: string | null;
  location: string;
  ts: number;
  subject: string;
  source: string;
  refs: string[];
  facts: Record<string, unknown>;
  state: AlertState;
  /** The model that closed the case of an anomaly alert raised by a verdict; null when unknown. */
  decided_by?: string | null;
  history: { state: AlertState; by: string; at: number; note?: string }[];
}

export interface AlertSummary {
  by_state: Record<AlertState, number>;
  open_by_kind: Record<RuleKind, number>;
  open_by_severity: Partial<Record<Severity, number>>;
}

/** The steps a person can take on an alert, as the server names them in the address. */
export type AlertStep = "acknowledge" | "resolve" | "false-alarm";

/** One watched identity. Times are wall clock Unix seconds, not footage time. */
export interface WatchEntry {
  global_id: string;
  reason: string;
  expires_at: number;
  via: "identity" | "photo";
  added_by: string;
  added_at: number;
  updated_by: string;
  updated_at: number;
  active: boolean;
}

export interface Watchlist {
  entries: WatchEntry[];
  max_days: number;
  /** Enabled identity rules that alert on the watchlist; none means listing someone alerts nobody. */
  rules: { rule_id: string; name: string }[];
  now: number;
}

export interface WatchChange {
  seq: number;
  ts: number;
  kind: "watchlist_added" | "watchlist_changed" | "watchlist_removed";
  actor: string;
  payload: { global_id: string; reason?: string; expires_at?: number; via?: string; note?: string; changed?: Record<string, { from: unknown; to: unknown }> };
}

export interface AuthConfig {
  google_client_id: string | null;
  allow_signup: boolean;
  reset_delivery: "email" | "admin";
  required: boolean;
  allowed_email_domains: string[];
  roles: string[];
}

export interface Account {
  pseudonym: string;
  /** Roles by site id; "*" means every site. */
  roles: Record<string, string[]>;
  status: "pending" | "active" | "disabled";
  email: string | null;
  google: boolean;
  created_at: number | null;
  requested_role: string | null;
}

export const auth = {
  config: () => request<AuthConfig>("/api/auth/config"),
  login: (pseudonym: string, password: string) =>
    request<Session & { token: string; expires: number }>("/api/auth/login", json({ pseudonym, password })),
  google: (credential: string) => request<Session & { token: string; expires: number }>("/api/auth/google", json({ credential })),
  signup: (body: { pseudonym: string; email: string; password: string; requested_role: string }) =>
    request<{ pseudonym: string; status: string; message: string }>("/api/auth/signup", json(body)),
  forgot: (identifier: string) => request<{ message: string }>("/api/auth/forgot", json({ identifier })),
  reset: (token: string, password: string) => request<{ message: string }>("/api/auth/reset", json({ token, password })),
  logout: () => request<{ ok: boolean }>("/api/auth/logout", { method: "POST" }),
  me: () => request<Session>("/api/auth/me"),
};

export const users = {
  list: () => request<Account[]>("/api/users"),
  create: (body: { pseudonym: string; password: string; roles: string[]; site?: string; email?: string }) => request<Account>("/api/users", json(body)),
  /** Set the roles on one site ("*" for every site), keeping the account's roles on other sites. */
  setRoles: (pseudonym: string, roles: string[], site = "*") => request<Account>(`/api/users/${encodeURIComponent(pseudonym)}/roles`, json({ roles, site })),
  setStatus: (pseudonym: string, status: "active" | "disabled") =>
    request<Account>(`/api/users/${encodeURIComponent(pseudonym)}/status`, json({ status })),
  resets: () => request<{ pseudonym: string; requested_at: number }[]>("/api/users/resets"),
  resetLink: (pseudonym: string) => request<{ link: string; note: string }>(`/api/users/${encodeURIComponent(pseudonym)}/reset-link`, { method: "POST" }),
};

export const annotate = {
  studies: () => request<StudySummary[]>("/api/annotate/studies"),
  next: (studyId: string) => request<ReviewItem | { done: true; study_id: string }>(`/api/annotate/next?study_id=${encodeURIComponent(studyId)}`),
  submit: (body: {
    study_id: string;
    item_id: string;
    action: "accepted" | "edited" | "rejected" | "unsure";
    final_label?: string | null;
    event_times_ms: number[];
    replays: number;
    note?: string;
    time_range?: { start_s: number; end_s: number };
  }) => request<{ review_id: string; seconds: number; idle_seconds: number }>("/api/annotate/submit", json(body)),
  undo: (studyId: string) => request<{ undone: string; item_id: string }>("/api/annotate/undo", json({ study_id: studyId })),
  studyOptions: () => request<{ tasks: { name: string; awaiting: number }[]; annotators: string[] }>("/api/annotate/study-options"),
  createStudy: (body: { tasks: string[]; annotators: string[]; size: number; double_fraction: number; name: string }) =>
    request<{ study_id: string; queue_id: string; annotators: string[] }>("/api/annotate/study", json(body)),
  disagreements: (studyId: string) => request<Disagreement[]>(`/api/annotate/disagreements?study_id=${encodeURIComponent(studyId)}`),
  adjudicate: (body: { study_id: string; item_id: string; final_label: string }) =>
    request<{ review_id: string }>("/api/annotate/adjudicate", json(body)),
  dashboard: (studyId: string) => request<Record<string, unknown>>(`/api/annotate/dashboard?study_id=${encodeURIComponent(studyId)}`),
  exportCsv: (studyId: string) => request<{ file: string; note: string }>(`/api/annotate/export?study_id=${encodeURIComponent(studyId)}`),
};

export interface PipelineJob {
  job_id: string;
  kind: string;
  label: string;
  status: "running" | "done" | "failed";
  started: number;
  finished: number | null;
  by: string;
  result: Record<string, unknown> | null;
  error: string | null;
}

export interface PipelineOverview {
  sites: string[];
  current_site: string;
  jobs: PipelineJob[];
  cvat: { base_url: string; configured: boolean; reachable: boolean; note: string };
  companion: { enabled: boolean; edges: number; min_days: number; persistent: boolean };
}

export interface CompanionRow {
  a: string;
  b: string;
  days: number;
  seconds: number;
  counts: boolean;
}

export const pipeline = {
  overview: () => request<PipelineOverview>("/api/pipeline/overview"),
  job: (id: string) => request<PipelineJob>(`/api/pipeline/jobs/${encodeURIComponent(id)}`),
  runAuto: (body: Record<string, unknown>) => request<PipelineJob>("/api/pipeline/auto", json(body)),
  cvatPush: (body: Record<string, unknown>) => request<PipelineJob>("/api/pipeline/cvat/push", json(body)),
  cvatPull: (clipId: string) => request<Record<string, unknown>>("/api/pipeline/cvat/pull", json({ clip_id: clipId })),
  cvatClips: () => request<{ clip_id: string; tracks: number; auto: number; corrected: number; new: number }[]>("/api/pipeline/cvat/clips"),
  companions: () => request<{ enabled: boolean; edges: number; min_days: number; rows: CompanionRow[]; note: string }>("/api/pipeline/companions"),
  setCompanion: (enabled: boolean) => request<PipelineOverview["companion"]>("/api/pipeline/companions/enable", json({ enabled })),
};

// Admin, sites (GET /api/admin/site). Recording names never appear: a camera lists how many recordings
// it has and of what kind.
export interface AdminSiteCamera {
  camera_id: string;
  name: string;
  location: string;
  source: "file" | "stream" | "records only";
  recordings: number;
  first: number | null;
  last: number | null;
}

export interface AdminSite {
  site: string;
  data_class: "public" | "campus";
  timezone: string;
  records_only: boolean;
  cameras: AdminSiteCamera[];
  perception: { detector: string; pose: string; sample_fps: number; cache: boolean };
  /** The Module 2 calibration actually loaded, from the newest module_loaded record. */
  calibration: {
    loaded_at: number | null;
    source: string | null;
    values: Record<string, number>;
    embedder: string | null;
    gait: string | null;
    /** The configured file name on a public site, true on a campus site, null when none is set. */
    configured_file: string | boolean | null;
  };
  agent: { provider: string; model: string | null; fallback: string | null };
}

export interface KaggleRun {
  name: string;
  kernel: string | null;
  status: string | null;
  gpu: boolean;
  accelerator: string | null;
  started_at: number | null;
  finished_at: number | null;
  commit: string | null;
  datasets: string[];
  inputs: string[];
  pushes: number;
  error: string | null;
}

// Admin, data and jobs (GET /api/admin/data). Names are null on a campus site.
export interface AdminData {
  site: string;
  data_class: "public" | "campus";
  recordings: { files: number; present: number; bytes: number; streams: number; missing: string[] | null; days: string[] };
  perception_cache: { present: boolean; bytes: number | null; modified: number | null; name: string | null } | null;
  store: { backend: string; counts: Record<string, number> };
  kaggle_runs: KaggleRun[];
  checked_at: number;
}

export type AuditGroup = "sign_in" | "accounts" | "alerts" | "corrections" | "watchlist" | "notifications";

export interface AuditRecord {
  seq: number;
  ts: number;
  kind: string;
  group: AuditGroup;
  actor: string;
  payload: Record<string, unknown>;
}

export interface AuditPage {
  site: string;
  total: number;
  records: AuditRecord[];
  groups: AuditGroup[];
}

export interface PushDevice {
  token_id: string;
  platform: string;
  registered_at: number;
}

export interface NotifyPreference {
  kinds: RuleKind[];
  min_severity: Severity;
  updated_at?: number;
}

// Profile, notifications (GET /api/alerts/my-notifications): the caller's own devices and choice on this site.
export interface MyNotifications {
  pseudonym: string;
  site: string;
  push: { available: boolean; reason: string };
  devices: PushDevice[];
  preference: NotifyPreference | null;
  kinds: RuleKind[];
  severities: Severity[];
}

export const api = {
  playback: (cameraId: string) => request<{ ref: string; url: string } | undefined>(`/api/live/playback?camera_id=${encodeURIComponent(cameraId)}`),
  health: () => request<Health>("/api/health"),
  sites: () => request<SiteInfo[]>("/api/sites"),
  cameras: () => request<CameraInfo[]>("/api/cameras"),
  events: (p: { status?: string; camera_id?: string; limit?: number } = {}) =>
    request<ParallaxEvent[]>(`/api/events${qs(p)}`),
  event: (id: string) => request<ParallaxEvent>(`/api/events/${enc(id)}`),
  ack: (id: string, operator = OPERATOR) => request<ParallaxEvent>(`/api/events/${enc(id)}/ack`, post({ operator })),
  cases: (limit = 100) => request<Case[]>(`/api/cases${qs({ limit })}`),
  caseDetail: (id: string) => request<CaseDetail>(`/api/cases/${enc(id)}`),
  correct: (id: string, verdict: Verdict, note: string, operator = OPERATOR) =>
    request<Correction>(`/api/cases/${enc(id)}/correct`, post({ verdict, note, operator })),
  replay: (id: string) => request<ReplayResult>(`/api/cases/${enc(id)}/replay`),
  ask: (question: string) => request<Case>("/api/ask", post({ question })),
  identities: (limit = 200) => request<IdentitySummary[]>(`/api/identities${qs({ limit })}`),
  identity: (gid: string) => request<IdentityDetail>(`/api/identities/${enc(gid)}`),
  reviewTeacherLink: (global_id: string, name: string, status: "confirmed" | "rejected") =>
    request<TeacherLink>("/api/teachers/links/review", post({ global_id, name, status })),
  tracklets: (p: { camera_id?: string; global_id?: string; limit?: number } = {}) =>
    request<Tracklet[]>(`/api/tracklets${qs(p)}`),
  search: (body: SearchRequest) => request<SearchResponse>("/api/search", post(body)),
  searchByImage: (r: ImageSearchRequest) => {
    // Multipart: the browser sets the content type and boundary itself, so no JSON header is sent.
    const form = new FormData();
    form.append("photo", r.photo);
    form.append("reason", r.reason);
    form.append("ts_from", String(r.ts_from));
    form.append("ts_to", String(r.ts_to));
    if (r.camera_ids.length) form.append("camera_ids", r.camera_ids.join(","));
    if (r.mask_faces !== undefined) form.append("mask_faces", String(r.mask_faces));
    return request<ImageSearchResponse>("/api/search/image", { method: "POST", body: form });
  },
  activity: (p: { camera_id?: string; limit?: number } = {}) => request<ActivitySummary[]>(`/api/activity${qs(p)}`),
  registry: () => request<RegistryIndex | unknown[]>("/api/registry"),
  evalRuns: () => request<EvalRun[]>("/api/eval/runs"),
  evalRun: (id: string) => request<EvalRun>(`/api/eval/runs/${enc(id)}`),
  trainingResults: () => request<TrainingResults>("/api/training/results"),
  evalSuites: () => request<EvalSuiteInfo[]>("/api/eval/suites"),
  evalStart: (suites: string[]) => request<EvalJob>("/api/eval/run", post({ suites })),
  gateStart: (module: string, component: string, version: string) =>
    request<EvalJob>(`/api/registry/${enc(module)}/${enc(component)}/${enc(version)}/gate`, post({})),
  evalJobs: () => request<EvalJob[]>("/api/eval/jobs"),
  evalJob: (id: string) => request<EvalJob>(`/api/eval/jobs/${enc(id)}`),
  attireAnalysis: (limit = 96) => request<AttireAnalysis>(`/api/analysis/attire${qs({ limit })}`),
  logVerify: () => request<LogVerify>("/api/log/verify"),
  metrics: () => request<LiveMetrics>("/api/metrics/live"),
  siteLayout: () => request<SiteLayout>("/api/spatial/layout"),
  identityPath: (gid: string) => request<IdentityPath>(`/api/identities/${enc(gid)}/path`),
  alerts: (q: { state?: AlertState; kind?: RuleKind; limit?: number } = {}) => request<SiteAlert[]>(`/api/alerts${qs({ ...q })}`),
  alertSummary: () => request<AlertSummary>("/api/alerts/summary"),
  alertStep: (id: string, step: AlertStep, note = "") => request<SiteAlert>(`/api/alerts/${enc(id)}/${step}`, json({ note })),
  alertRules: () => request<AlertRule[]>("/api/alert-rules"),
  saveRule: (r: Partial<AlertRule>) =>
    r.rule_id ? request<AlertRule>(`/api/alert-rules/${enc(r.rule_id)}`, { method: "PUT", body: JSON.stringify(r) }) : request<AlertRule>("/api/alert-rules", json(r)),
  deleteRule: (id: string) => request<{ deleted: string }>(`/api/alert-rules/${enc(id)}`, { method: "DELETE" }),
  testSignal: (b: { kind: RuleKind; camera_id?: string | null; subject: string; facts: Record<string, unknown> }) =>
    request<{ raised: { alert_id: string; rule_id: string; rule_name: string; severity: Severity }[]; rules_checked: string[] }>("/api/alerts/test-signal", json(b)),
  adminSite: (site?: string) => request<AdminSite>(`/api/admin/site${qs({ site })}`),
  adminData: () => request<AdminData>("/api/admin/data"),
  audit: (q: { group?: AuditGroup; q?: string; limit?: number } = {}) => request<AuditPage>(`/api/admin/audit${qs({ ...q })}`),
  myNotifications: () => request<MyNotifications>("/api/alerts/my-notifications"),
  saveNotifications: (p: NotifyPreference) =>
    request<NotifyPreference>("/api/alerts/my-notifications", { method: "PUT", body: JSON.stringify(p) }),
  removeDevice: (id: string) => request<{ removed: string }>(`/api/alerts/push-tokens/${enc(id)}`, { method: "DELETE" }),
  registerPushToken: (token: string, platform = "web") => request<PushDevice>("/api/alerts/push-tokens", json({ token, platform })),
  labelReleases: () => request<{ releases: LabelRelease[] }>("/api/label/releases"),
  labelRelease: (id: string) => request<LabelRelease>(`/api/label/releases/${enc(id)}`),
  labelQuality: () => request<LabelQuality>("/api/label/quality"),
  timetable: () => request<TimetableOverview>("/api/timetable"),
  analyticsCatalogue: () => request<AnalyticsCatalogue>("/api/analytics"),
  personLook: (gid: string) => request<PersonLook>(`/api/identities/${enc(gid)}/look`),
  setClassMode: (room: string, start: number, mode: ClassMode["mode"]) =>
    request<ClassMode>("/api/classes/mode", { method: "PUT", body: JSON.stringify({ room, start, mode }) }),
  classDetail: (room: string, start: number) => request<ClassDetail>(`/api/analytics/class${qs({ room, start })}`),
  analytic: <T,>(name: string, q: AnalyticsQuery = {}) => request<T>(`/api/analytics/${enc(name)}${qs({ ...q })}`),
  watchlist: () => request<Watchlist>("/api/watchlist"),
  watchlistHistory: () => request<WatchChange[]>("/api/watchlist/history"),
  watch: (b: { global_id: string; reason: string; expires_at: number; via: "identity" | "photo" }) => request<WatchEntry>("/api/watchlist", json(b)),
  rewatch: (gid: string, b: { reason?: string; expires_at?: number }) =>
    request<WatchEntry>(`/api/watchlist/${enc(gid)}`, { method: "PUT", body: JSON.stringify(b) }),
  unwatch: (gid: string, note = "") => request<{ removed: string }>(`/api/watchlist/${enc(gid)}${qs({ note: note || undefined })}`, { method: "DELETE" }),
};

export const streamUrl = (cameraId: string) => `/api/stream/${enc(cameraId)}`;
export const snapshotUrl = (cameraId: string) => `/api/snapshot/${enc(cameraId)}`;
// Larger, with no box or label drawn in: a camera's own detail view draws those itself from live
// track data, so they stay legible at full screen instead of the wall tile's small, fixed size.
export const rawSnapshotUrl = (cameraId: string) => `/api/snapshot/${enc(cameraId)}/raw`;
export const evidenceUrl = (ref: string) => `/api/evidence/${enc(ref)}`;

// A clip is named by one of an evidence reference, an event id or a tracklet id.
export type ClipSubject = { ref: string } | { event_id: string } | { tracklet_id: string };
export const clipUrl = (s: ClipSubject) => `/api/clip${qs(s)}`;

// Explanation sentences may name their citations under a few keys.
export function sentenceCites(s: ExplanationSentence | string): string[] {
  if (typeof s === "string") return [];
  const c = s.claim_ids ?? s.cites ?? s.claims ?? s.citations;
  return Array.isArray(c) ? c.map(String) : [];
}

export function sentenceText(s: ExplanationSentence | string): string {
  if (typeof s === "string") return s;
  return typeof s.text === "string" ? s.text : String(s.sentence ?? "");
}

/** One person in one class: when they came and went, what they were seen doing, and a register suggestion. */
export interface ClassPerson {
  person: string;
  name?: string | null;
  role: "student" | "teacher" | null;
  first_seen: number;
  last_seen: number;
  time_in_s: number;
  observed_share: number | null;
  late: boolean;
  left_early: boolean;
  samples: number;
  activity_shares: Record<string, number>;
  posture_shares: Record<string, number>;
  on_task_share: number | null;
  objects: string[];
  recommendation: "present" | "review" | "ignore";
  recommendation_reason: string;
}

/** One class in detail, from /api/analytics/class. */
export type ClassDetail = ClassKey & {
  site_id: string;
  found: true;
  head_count: number;
  observed_from: number | null;
  observed_to: number | null;
  late_ready: boolean;
  early_exit_ready: boolean;
  suggest_present: number;
  suggest_review: number;
  brief_ids: number;
  unidentified_fragments: number;
  students_with_samples: number;
  on_task_students: number;
  phone_share: number | null;
  writing_share: number | null;
  on_task_share: number | null;
  teacher_ids: string[];
  teacher_activity_shares: Record<string, number>;
  series: { bin_start: number; seen: number; on_task: number; phones: number; writing: number }[];
  bin_seconds: number;
  rows: ClassPerson[];
  late_after_seconds: number;
  early_exit_seconds: number;
  min_presence_seconds: number;
  off_task_activities: string[];
  mode: ClassMode;
  mode_labels: Record<ClassMode["mode"], string>;
  mode_suggestion: { mode: ClassMode["mode"]; bins: number; from: number; to: number; reason: string } | null;
  alerts?: { event_id: string; kind: string; camera_id: string; ts: number; severity: string; status: string; person?: string | null }[];
};

/** What a class is running, set by a teacher or operator; it decides how serious a phone is. */
export interface ClassMode {
  key: string;
  room: string;
  start: number;
  mode: "lecture" | "closed_book" | "open_book";
  set_by: string | null;
  ts: number | null;
  note?: string;
}

/** A person in the ground truth's own words, for the live hover card. */
export interface PersonLook {
  global_id: string;
  seen_at: number | null;
  camera_id: string | null;
  attire: Record<string, { value: string; source: "attribute model" | "behaviour labeller" }>;
  carried: string[];
  behaviour: { ts: number; role: string; posture: string; activity: string; teacher_activity: string; producer?: string | null } | null;
  pedestrian_model?: string | null;
  phone_share_last_hour?: number | null;
}

// Search results grouped by person (Module 3): the sightings listed under a row, and the sex
// filter a query naming a sex applies.
export interface SearchSighting {
  tracklet_id: string;
  camera_id: string;
  ts: number;
  grouped_by?: "person id" | "similar look, same camera";
  similarity?: number;
}

export interface SearchSexFilter {
  wanted: "female" | "male" | null;
  note?: string;
  attribute?: string;
  dropped?: number;
  not_scored?: number;
  vlm?: string;
  vlm_checked?: number;
  vlm_dropped?: number;
}

export interface GroupedSearchHit extends SearchHit {
  other_sightings?: SearchSighting[];
  /** The vision model's description of this sighting, when it has one. */
  caption?: string;
}

export interface GroupedSearchResponse extends SearchResponse {
  results: GroupedSearchHit[];
  sex_filter?: SearchSexFilter;
  /** Who read the query: the local reasoning model, or the word rules and why. */
  understanding?: { by: string; reason?: string; sex?: string; things?: string[][] };
  captions?: { used: boolean; described?: number; of?: number };
}
