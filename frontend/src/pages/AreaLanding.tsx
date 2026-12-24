import { useEffect, useState, type ReactNode } from "react";
import { Link } from "react-router-dom";
import { annotate, api } from "../api";
import { areaByKey, type Area } from "../areas";
import { Reveal } from "../motion";
import { useSession } from "../session";
import { PipelineStatus } from "../shell";
import { InsightsDashboard, InvestigateDashboard, MonitorDashboard } from "./Dashboards";

// The page an area opens on: one line on what the area is for, its screens with one line each, and
// a small live summary read from the server. A number that could not be read says so instead of
// showing zero.

interface Stat {
  label: string;
  value: string;
  to?: string;
  tone?: "accent" | "plain";
}

const UNREAD = "Not available";

/** A count from a list fetched with a limit; at the limit the count is shown as a lower bound. */
const countOf = (n: number, limit: number) => (n >= limit ? `${limit}+` : String(n));

function useStats(area: Area["key"]): Stat[] | null {
  const [stats, setStats] = useState<Stat[] | null>(null);
  useEffect(() => {
    let live = true;
    const settle = async (): Promise<Stat[]> => {
      const read = async <T,>(p: Promise<T>): Promise<T | null> => {
        try {
          return await p;
        } catch {
          return null;
        }
      };
      if (area === "monitor") {
        const [open, cams] = await Promise.all([read(api.alertSummary()), read(api.cameras())]);
        return [
          { label: "Open alerts", value: open?.by_state ? String(open.by_state.raised + open.by_state.acknowledged) : UNREAD, to: "/monitor/alerts", tone: "accent" },
          { label: "Cameras processing", value: cams ? `${cams.filter((c) => c.running).length} of ${cams.length}` : UNREAD, to: "/monitor/live" },
        ];
      }
      if (area === "investigate") {
        const [cases, ids] = await Promise.all([read(api.cases(500)), read(api.identities(1000))]);
        return [
          { label: "Cases", value: cases ? countOf(cases.length, 500) : UNREAD, to: "/investigate/cases", tone: "accent" },
          { label: "Identities", value: ids ? countOf(ids.length, 1000) : UNREAD, to: "/investigate/people" },
          { label: "Provisional identities", value: ids ? String(ids.filter((i) => i.provisional).length) : UNREAD, to: "/investigate/people" },
        ];
      }
      if (area === "insights") {
        const windows = await read(api.activity({ limit: 500 }));
        return [{ label: "Activity windows recorded", value: windows ? countOf(windows.length, 500) : UNREAD, to: "/insights/activity", tone: "accent" }];
      }
      if (area === "label") {
        const studies = await read(annotate.studies());
        const waiting = studies ? studies.reduce((n, s) => n + Math.max(0, s.items - (s.done ?? 0)), 0) : null;
        return [
          { label: "Items waiting", value: waiting === null ? UNREAD : String(waiting), to: "/label/review", tone: "accent" },
          { label: "Studies", value: studies ? String(studies.length) : UNREAD },
        ];
      }
      return [];
    };
    void settle().then((s) => live && setStats(s));
    return () => {
      live = false;
    };
  }, [area]);
  return stats;
}

export function AreaLanding({ area, children, summary = true }: { area: Area["key"]; children?: ReactNode; summary?: boolean }) {
  const a = areaByKey(area);
  const { hasRole, isRole, canAct } = useSession();
  const screens = a.screens.filter((s) => s.allow({ hasRole, isRole, canAct }));
  const stats = useStats(area);
  return (
    <div className="page area-landing">
      <header className="area-head rise">
        <h1>{a.label}</h1>
        <p className="area-lede">{a.text}</p>
      </header>
      {summary && area !== "admin" ? (
        <div className="area-stats rise" aria-label={`${a.label} summary`} aria-busy={stats === null}>
          {stats === null
            ? [0, 1].map((i) => <div key={i} className="area-stat skeleton" />)
            : stats.map((s) => {
                const body = (
                  <>
                    <span className="area-stat-value num">{s.value}</span>
                    <span className="area-stat-label">{s.label}</span>
                  </>
                );
                const cls = `area-stat${s.tone === "accent" ? " accent" : ""}`;
                return s.to ? (
                  <Link key={s.label} to={s.to} className={cls}>
                    {body}
                  </Link>
                ) : (
                  <div key={s.label} className={cls}>
                    {body}
                  </div>
                );
              })}
        </div>
      ) : null}
      {children}
      <section className="area-screens" aria-label={`${a.label} screens`}>
        {screens.map((s, i) => (
          <Reveal key={s.path} delay={i * 50}>
            <Link to={s.path} className="area-screen">
              <strong>{s.label}</strong>
              <span>{s.text}</span>
            </Link>
          </Reveal>
        ))}
      </section>
    </div>
  );
}

export const MonitorLanding = () => (
  <AreaLanding area="monitor">
    <MonitorDashboard />
    <PipelineStatus />
  </AreaLanding>
);
export const InvestigateLanding = () => (
  <AreaLanding area="investigate">
    <InvestigateDashboard />
  </AreaLanding>
);
export const InsightsLanding = () => (
  <AreaLanding area="insights">
    <InsightsDashboard />
  </AreaLanding>
);
