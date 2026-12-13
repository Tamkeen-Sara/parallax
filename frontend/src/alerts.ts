// How an alert of the engine reads to a guard: a short name, one sentence on what was measured, and
// where its evidence is. Each of the five kinds carries its own facts, so each has its own wording.
import type { ClipSubject, SiteAlert } from "./api";
import { fmtDuration, humanize } from "./util";

const text = (v: unknown): string => (typeof v === "string" ? v : "");
const num = (v: unknown): number | null => (typeof v === "number" && Number.isFinite(v) ? v : null);

export function alertTitle(a: SiteAlert): string {
  const f = a.facts;
  switch (a.kind) {
    case "anomaly":
      return humanize(text(f.event_kind)) || a.rule_name;
    case "identity":
      return "Watchlist match";
    case "movement":
      return humanize(text(f.type)) || a.rule_name;
    case "analytics":
      return `${humanize(text(f.metric)) || "Measured value"} limit crossed`;
    case "health":
      return { frozen: "Camera picture frozen", offline: "Camera offline", dropped_frames: "Camera frames dropped" }[text(f.check)] ?? "Camera health";
  }
}

export function alertSentence(a: SiteAlert): string {
  // A test says so before anything else, so nobody walks to a camera because of one.
  if (a.source === "test_signal") return `A test of the rule "${a.rule_name}". Nothing happened on the camera.`;
  const f = a.facts;
  switch (a.kind) {
    case "anomaly":
      if (f.outcome !== "abnormal") return "It was flagged and then confirmed by the second look.";
      // The scripted planner only follows fixed steps, so its verdict is never presented as the agent's.
      if (a.decided_by?.startsWith("scripted")) return "The offline script, not the reasoning agent, closed the case as abnormal. Check the evidence yourself.";
      return a.decided_by ? `The reasoning agent (${a.decided_by}) read the evidence and found it abnormal.` : "Its case was closed as abnormal.";
    case "identity":
      return `Module 2 recognised ${text(f.global_id) || "someone"} from the watchlist${num(f.score) !== null ? ` with a match score of ${num(f.score)!.toFixed(2)}` : ""}.`;
    case "movement": {
      const dwell = num(f.dwell_s);
      if (f.type === "loitering" && dwell !== null) return `Someone stayed in the zone for ${fmtDuration(dwell)}.`;
      if (f.type === "wrong_way") return "Someone moved against the allowed direction.";
      if (f.type === "after_hours") return "Someone was in the zone outside its hours.";
      return "Someone entered the zone.";
    }
    case "analytics":
      return `${humanize(text(f.metric)) || "The value"} measured ${num(f.value) ?? "an unknown value"}.`;
    case "health": {
      const s = num(f.seconds);
      const rate = num(f.rate);
      if (f.check === "frozen") return `The picture has not changed${s !== null ? ` for ${fmtDuration(s)}` : ""}. What happens in front of this camera is not being seen.`;
      if (f.check === "dropped_frames") return `${rate !== null ? `${Math.round(rate * 100)} percent of frames were` : "Frames were"} skipped to keep up.`;
      return "The feed cannot be read. What happens in front of this camera is not being seen.";
    }
  }
}

/** The page that holds an alert's evidence, or null when nothing is stored for it, as for a test. */
export function alertEvidence(a: SiteAlert): { to: string; label: string } | null {
  if (a.source !== "test_signal") {
    if (a.kind === "anomaly") return { to: `/investigate/events/${encodeURIComponent(a.subject)}`, label: "Open the evidence" };
    const gid = text(a.facts.global_id);
    if (a.kind === "identity" && gid) return { to: `/investigate/people/${encodeURIComponent(gid)}`, label: `Open ${gid}` };
  }
  return a.camera_id ? { to: `/monitor/cameras/${encodeURIComponent(a.camera_id)}`, label: "Open the camera" } : null;
}

export function alertClip(a: SiteAlert): ClipSubject | null {
  if (a.source === "test_signal") return null;
  if (a.kind === "anomaly") return { event_id: a.subject };
  if (a.kind === "identity" && a.refs[0]) return { tracklet_id: a.refs[0] };
  return null;
}

export const isClosed = (a: SiteAlert) => a.state === "resolved" || a.state === "false_alarm";

/** Who took the alert: the person of its acknowledge step. */
export const takenBy = (a: SiteAlert) => a.history.find((h) => h.state === "acknowledged")?.by ?? null;

/** Whether a person took any step on it, so a closed alert stays under Mine for whoever closed it. */
export const touchedBy = (a: SiteAlert, who: string) => a.history.some((h) => h.by === who);
