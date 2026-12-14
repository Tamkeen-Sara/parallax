// The five areas of the console and their screens (docs/mvp/IA.md). The rail, the landing pages and
// the profile all read this one list, so a screen appears in every place or in none.

export interface Access {
  /** True when the account may open screens for one of these roles (see session.hasRole). */
  hasRole: (...roles: ("viewer" | "operator" | "annotator" | "adjudicator" | "site_admin" | "admin")[]) => boolean;
  /** True only when the account itself holds one of these roles. */
  isRole: (...roles: ("viewer" | "operator" | "annotator" | "adjudicator" | "site_admin" | "admin")[]) => boolean;
  /** Whether the account may change things an operator changes. */
  canAct: boolean;
}

export interface Screen {
  path: string;
  label: string;
  /** One line saying what the screen is for. */
  text: string;
  allow: (a: Access) => boolean;
  /** A heading in the rail above this screen, for the Technical group of Admin. */
  group?: string;
}

export interface Area {
  key: "monitor" | "investigate" | "insights" | "label" | "admin";
  label: string;
  path: string;
  /** One line saying what the area is for. */
  text: string;
  allow: (a: Access) => boolean;
  screens: Screen[];
}

const reader = (a: Access) => a.hasRole("operator");
const actor = (a: Access) => a.hasRole("operator") && a.canAct;
const siteAdmin = (a: Access) => a.hasRole("admin");
const accounts = (a: Access) => a.isRole("admin");

export const AREAS: Area[] = [
  {
    key: "monitor",
    label: "Monitor",
    path: "/monitor",
    text: "What is happening now: every camera, the alerts that need a decision, and the site as a whole.",
    allow: reader,
    screens: [
      { path: "/monitor/live", label: "Live", text: "Every camera with the people in view, and the alerts beside them.", allow: reader },
      { path: "/monitor/alerts", label: "Alerts", text: "The alert queue: acknowledge, open the evidence, see what was handled.", allow: reader },
      { path: "/monitor/site", label: "Site in 3D", text: "Every camera where it stands, the people it sees and open alerts; click one to watch it.", allow: reader },
    ],
  },
  {
    key: "investigate",
    label: "Investigate",
    path: "/investigate",
    text: "Looking into something that happened: cases, events, people, search and questions to the agent.",
    allow: reader,
    screens: [
      { path: "/investigate/cases", label: "Cases", text: "Agent cases, each verdict with the evidence it cites.", allow: reader },
      { path: "/investigate/events", label: "Events", text: "Every event raised, filtered by kind, status, camera and time.", allow: reader },
      { path: "/investigate/people", label: "People", text: "Pseudonymous identities across cameras, with their sightings.", allow: reader },
      { path: "/investigate/search", label: "Search", text: "Find a person from a description of what they wore or carried.", allow: reader },
      { path: "/investigate/photo-search", label: "Photo search", text: "Find a person from a photo, with a reason and a time window.", allow: actor },
      { path: "/investigate/watchlist", label: "Watchlist", text: "People to be alerted about, each with a reason and an expiry; every change is logged.", allow: actor },
      { path: "/investigate/ask", label: "Ask the agent", text: "A question in plain words, answered with cited evidence.", allow: actor },
    ],
  },
  {
    key: "insights",
    label: "Insights",
    path: "/insights",
    text: "Patterns over time: analytics, the activity log per camera and window, and the attire analysis.",
    allow: reader,
    screens: [
      { path: "/insights/analytics", label: "Analytics", text: "Occupancy, flows, dwell, activity counts, unknown person rate and camera health, each with its source.", allow: reader },
      { path: "/insights/classes", label: "Classes", text: "Per class against the timetable: attendance, late arrivals, early exits and what was visible.", allow: reader },
      { path: "/insights/activity", label: "Activity log", text: "A summary per camera and window, with one entry per person.", allow: reader },
      { path: "/insights/attire", label: "Attire analysis", text: "How attire affects each evidence channel; an evaluation slice, never an alert rule.", allow: siteAdmin },
    ],
  },
  {
    key: "label",
    label: "Label",
    path: "/label",
    text: "Annotation work: your assigned items, settling disagreements, and the studies behind them.",
    allow: (a) => a.isRole("annotator", "adjudicator") || a.hasRole("admin"),
    screens: [
      { path: "/label/review", label: "Review", text: "The focused labelling screen for your next item.", allow: (a) => a.isRole("annotator") || a.hasRole("admin") },
      { path: "/label/adjudicate", label: "Adjudicate", text: "Items two annotators labelled differently, with the evidence.", allow: (a) => a.isRole("adjudicator") || a.hasRole("admin") },
      { path: "/label/studies", label: "Studies", text: "Create a study and read its results by annotator and condition.", allow: siteAdmin },
      { path: "/label/releases", label: "Releases", text: "Frozen label releases, what they hold and the models trained on them.", allow: siteAdmin },
      { path: "/label/quality", label: "Pipeline quality", text: "Proposer and judge accuracy per label type, auto accept and the retraining loop.", allow: siteAdmin },
    ],
  },
  {
    key: "admin",
    label: "Admin",
    path: "/admin",
    text: "Running the platform: accounts, models, evaluation, training and system health.",
    allow: siteAdmin,
    screens: [
      { path: "/admin/users", label: "Users", text: "Accounts, roles per site, approvals and password resets.", allow: accounts },
      { path: "/admin/sites", label: "Sites", text: "The sites you administer: data class, cameras, recordings, models and the calibration in use.", allow: siteAdmin },
      { path: "/admin/data", label: "Data and jobs", text: "Recordings, the perception cache, what the store holds and every Kaggle run with its status.", allow: siteAdmin },
      { path: "/admin/models", label: "Models", text: "Model bundles, their versions and the promotion gates.", allow: siteAdmin },
      { path: "/admin/evaluation", label: "Evaluation", text: "Run the suites and read what passed, what failed and why.", allow: siteAdmin },
      { path: "/admin/results", label: "Results", text: "Every recorded results table, with reproductions beside the paper's number.", allow: siteAdmin },
      { path: "/admin/training", label: "Training", text: "Metrics reported by training runs, and calibration.", allow: siteAdmin },
      { path: "/admin/rules", label: "Alert rules", text: "What raises an alert on this site, how severe it is and who receives it.", allow: siteAdmin },
      { path: "/admin/audit", label: "Audit log", text: "Sign ins, role changes, alert decisions, corrections and watchlist changes, read only.", allow: siteAdmin },
      { path: "/admin/system", label: "System", text: "Throughput, latency per stage, decisions by tier and log integrity.", allow: siteAdmin },
      { path: "/admin/technical/pipeline", label: "Pipeline tools", text: "Automatic labelling, CVAT exchange and the companion prior.", allow: siteAdmin, group: "Technical" },
    ],
  },
];

export const areaByKey = (key: Area["key"]): Area => AREAS.find((a) => a.key === key) as Area;

/** The area a path belongs to, or null for the profile and pages outside the areas. */
export function areaOf(pathname: string): Area | null {
  return AREAS.find((a) => pathname === a.path || pathname.startsWith(`${a.path}/`)) ?? null;
}

/** Every old address and where it now lives. Parameters (":id") carry over by name. */
export const REDIRECTS: [string, string][] = [
  ["/live", "/monitor/live"],
  ["/cases", "/investigate/cases"],
  ["/cases/:id", "/investigate/cases/:id"],
  ["/events/:id", "/investigate/events/:id"],
  ["/search", "/investigate/search"],
  ["/ask", "/investigate/ask"],
  ["/people", "/investigate/people"],
  ["/people/:gid", "/investigate/people/:gid"],
  ["/activity", "/insights/activity"],
  ["/work", "/label"],
  ["/review", "/label/review"],
  ["/adjudicate", "/label/adjudicate"],
  ["/admin/overview", "/admin"],
  ["/admin/registry", "/admin/models"],
  ["/admin/eval", "/admin/evaluation"],
  ["/admin/eval/:runId", "/admin/evaluation/:runId"],
  ["/admin/annotation", "/label/studies"],
  ["/admin/pipeline", "/admin/technical/pipeline"],
  ["/admin/attire", "/insights/attire"],
];
