import { useEffect, useState, type ReactNode } from "react";
import { Link, NavLink } from "react-router-dom";
import { clipUrl, evidenceUrl, type ClipSubject, type ClaimStatus, type EventStatus, type IdentityVerdictKind, type Severity, type Verdict } from "../api";
import { humanize } from "../util";

export function PageHeader({ title, sub, actions }: { title: string; sub?: ReactNode; actions?: ReactNode }) {
  return (
    <header className="page-head">
      <div>
        <h1>{title}</h1>
        {sub ? <p className="page-sub">{sub}</p> : null}
      </div>
      {actions ? <div className="page-actions">{actions}</div> : null}
    </header>
  );
}

export function SeverityBadge({ severity }: { severity: Severity | null | undefined }) {
  if (!severity) return null;
  return <span className={`badge sev sev-${severity}`}>{humanize(severity)}</span>;
}

const verdictLabel: Record<Verdict, string> = {
  normal: "Normal",
  abnormal: "Abnormal",
  insufficient: "Insufficient evidence",
  unknown_kind: "Unknown kind",
  answer: "Answer",
};

export function VerdictBadge({ verdict, severity, large }: { verdict: Verdict | null | undefined; severity?: Severity | null; large?: boolean }) {
  if (!verdict) return <span className={`badge verdict v-open${large ? " lg" : ""}`}>Open</span>;
  return (
    <span className={`badge verdict v-${verdict}${large ? " lg" : ""}`}>
      {verdictLabel[verdict] ?? humanize(verdict)}
      {verdict === "abnormal" && severity ? <span className="verdict-sev">{humanize(severity)}</span> : null}
    </span>
  );
}

export function EventStatusBadge({ status }: { status: EventStatus | string }) {
  return <span className={`badge status st-${status}`}>{humanize(status)}</span>;
}

export function ClaimStatusBadge({ status }: { status: ClaimStatus }) {
  return <span className={`badge claim cs-${status}`}>{humanize(status)}</span>;
}

export function IdVerdictDot({ verdict }: { verdict: IdentityVerdictKind | null | undefined }) {
  const v = verdict ?? "unknown";
  return <span className={`id-dot idv-${v}`} title={`Identity verdict: ${v}`} aria-label={`Identity verdict: ${v}`} />;
}

// A global identity tag. Tentative or provisional identities get a dashed outline.
export function GidChip({
  gid,
  verdict,
  tentative,
  link = true,
}: {
  gid: string | null | undefined;
  verdict?: IdentityVerdictKind | null;
  tentative?: boolean;
  link?: boolean;
}) {
  const v = verdict ?? (gid ? "known" : "unknown");
  const cls = `gid idv-${v}${tentative ? " tentative" : ""}`;
  const label = gid ?? "No identity";
  const body = (
    <>
      <span className="gid-notch" aria-hidden="true" />
      <span className="gid-text">{label}</span>
      {tentative ? <span className="gid-q" title="Tentative match">?</span> : null}
    </>
  );
  if (link && gid) {
    return (
      <Link className={cls} to={`/people/${encodeURIComponent(gid)}`} title={tentative ? `${gid}, tentative` : gid}>
        {body}
      </Link>
    );
  }
  return <span className={cls}>{body}</span>;
}

export function Thumb({ refId, alt, className, onClick }: { refId: string | null | undefined; alt: string; className?: string; onClick?: () => void }) {
  const [failed, setFailed] = useState(false);
  const cls = `thumb ${className ?? ""}`;
  if (!refId || failed) {
    return (
      <span className={`${cls} thumb-missing`} role="img" aria-label={`${alt}, no image`}>
        <svg viewBox="0 0 24 24" aria-hidden="true">
          <circle cx="12" cy="8" r="3.4" />
          <path d="M5 20c.8-4 3.6-6 7-6s6.2 2 7 6" />
        </svg>
      </span>
    );
  }
  const img = <img className={cls} src={evidenceUrl(refId)} alt={alt} loading="lazy" onError={() => setFailed(true)} />;
  return onClick ? (
    <button type="button" className="thumb-btn" onClick={onClick} aria-label={`Open ${alt}`}>
      {img}
    </button>
  ) : (
    img
  );
}

export function Empty({ title, children }: { title: string; children?: ReactNode }) {
  return (
    <div className="empty">
      <p className="empty-title">{title}</p>
      {children ? <div className="empty-body">{children}</div> : null}
    </div>
  );
}

export function ErrorNote({ message, onRetry }: { message: string; onRetry?: () => void }) {
  return (
    <div className="error-note" role="alert">
      <p>{message}</p>
      {onRetry ? (
        <button type="button" className="btn btn-quiet" onClick={onRetry}>
          Retry
        </button>
      ) : null}
    </div>
  );
}

export function Loading({ label = "Loading" }: { label?: string }) {
  return (
    <div className="loading" aria-live="polite">
      <span className="loading-bar" aria-hidden="true" />
      {label}
    </div>
  );
}

// Standard wrapper for an async section: loading, error and empty states in one place.
export function AsyncBlock<T>({
  state,
  empty,
  isEmpty,
  children,
}: {
  state: { data: T | undefined; error: string | null; loading: boolean; reload: () => void };
  empty: ReactNode;
  isEmpty?: (d: T) => boolean;
  children: (d: T) => ReactNode;
}) {
  if (state.data === undefined) {
    if (state.error) return <ErrorNote message={state.error} onRetry={state.reload} />;
    return <Loading />;
  }
  const emptyNow = isEmpty ? isEmpty(state.data) : Array.isArray(state.data) && state.data.length === 0;
  return (
    <>
      {state.error ? <ErrorNote message={`Showing the last loaded data. ${state.error}`} onRetry={state.reload} /> : null}
      {emptyNow ? empty : children(state.data)}
    </>
  );
}

export function Sparkline({ values, width = 120, height = 28, label }: { values: number[]; width?: number; height?: number; label: string }) {
  if (values.length < 2) return <svg className="spark" width={width} height={height} role="img" aria-label={`${label}, not enough data`} />;
  // Scale to the observed range so small changes stay visible; a flat series sits mid-height.
  const max = Math.max(...values);
  const flat = max === Math.min(...values);
  const min = flat ? max - 1 : Math.min(...values);
  const span = flat ? 2 : max - min;
  const step = width / (values.length - 1);
  const pts = values.map((v, i) => `${(i * step).toFixed(1)},${(height - 2 - ((v - min) / span) * (height - 4)).toFixed(1)}`);
  const last = pts[pts.length - 1].split(",");
  return (
    <svg className="spark" width={width} height={height} viewBox={`0 0 ${width} ${height}`} role="img" aria-label={label}>
      <polyline points={`0,${height} ${pts.join(" ")} ${width},${height}`} className="spark-area" />
      <polyline points={pts.join(" ")} className="spark-line" />
      <circle cx={last[0]} cy={last[1]} r="2.2" className="spark-dot" />
    </svg>
  );
}

export function KeyValue({ items }: { items: [string, ReactNode][] }) {
  return (
    <dl className="kv">
      {items.map(([k, v]) => (
        <div key={k} className="kv-row">
          <dt>{k}</dt>
          <dd>{v}</dd>
        </div>
      ))}
    </dl>
  );
}

// Plays the seconds of original footage around an event or a sighting. The server cuts the clip
// on first request, which can take a moment, so the player says so until the video can play.
export function ClipPlayer({ subject, caption, onClose }: { subject: ClipSubject; caption?: string; onClose: () => void }) {
  const [state, setState] = useState<"loading" | "ready" | "error">("loading");
  const [message, setMessage] = useState("");
  const url = clipUrl(subject);
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") onClose();
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [onClose]);

  // A video element reports no reason for a failure, so the reason is read from the API instead.
  const onError = async () => {
    setState("error");
    try {
      const res = await fetch(url, { headers: { Accept: "application/json" } });
      const body = await res.json();
      setMessage(typeof body?.detail === "string" ? body.detail : `The clip could not be loaded (${res.status}).`);
    } catch {
      setMessage("The clip could not be loaded. Check that the backend is running.");
    }
  };

  return (
    <div className="lightbox" role="dialog" aria-modal="true" aria-label={caption ?? "Footage clip"} onClick={onClose}>
      <figure onClick={(e) => e.stopPropagation()}>
        {state === "error" ? (
          <ErrorNote message={message || "Loading the reason for the failure."} />
        ) : (
          <>
            {state === "loading" ? <Loading label="Cutting the clip from the recording" /> : null}
            <video className="clip-video" src={url} controls autoPlay muted playsInline onCanPlay={() => setState("ready")} onError={onError} hidden={state !== "ready"} />
          </>
        )}
        <figcaption>
          <span>{caption ?? "Footage clip"}</span>
          <button type="button" className="btn btn-quiet" onClick={onClose} autoFocus>
            Close
          </button>
        </figcaption>
      </figure>
    </div>
  );
}

export function ClipButton({ onClick, label = "Watch clip", small = true }: { onClick: () => void; label?: string; small?: boolean }) {
  return (
    <button type="button" className={`btn clip-btn${small ? " btn-small" : ""}`} onClick={onClick}>
      <svg viewBox="0 0 24 24" aria-hidden="true" className="clip-icon">
        <path d="M8 5.5v13l10.5-6.5z" />
      </svg>
      {label}
    </button>
  );
}

// Full-size evidence viewer.
export function Lightbox({ refId, caption, onClose }: { refId: string; caption?: string; onClose: () => void }) {
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") onClose();
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [onClose]);
  return (
    <div className="lightbox" role="dialog" aria-modal="true" aria-label={caption ?? "Evidence image"} onClick={onClose}>
      <figure onClick={(e) => e.stopPropagation()}>
        <img src={evidenceUrl(refId)} alt={caption ?? "Evidence frame"} />
        <figcaption>
          <span>{caption ?? refId}</span>
          <button type="button" className="btn btn-quiet" onClick={onClose} autoFocus>
            Close
          </button>
        </figcaption>
      </figure>
    </div>
  );
}

// Search has two ways in: find a person by description, or ask the agent a question.
export function SearchTabs() {
  return (
    <nav className="tabs" aria-label="Search modes">
      <NavLink to="/search" className={({ isActive }) => `tab${isActive ? " active" : ""}`}>
        Find a person
      </NavLink>
      <NavLink to="/ask" className={({ isActive }) => `tab${isActive ? " active" : ""}`}>
        Ask the agent
      </NavLink>
    </nav>
  );
}
