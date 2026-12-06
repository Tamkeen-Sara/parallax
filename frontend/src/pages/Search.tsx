import { useState } from "react";
import { useNavigate } from "react-router-dom";
import { api, type SearchResponse } from "../api";
import { useSite } from "../cameras";
import { Empty, ErrorNote, GidChip, Loading, PageHeader, SearchTabs, Thumb } from "../components/ui";
import { fmtDateTime, fmtPct } from "../util";
import PhotoSearch from "./PhotoSearch";
import { useSession } from "../session";

function toTs(v: string): number | undefined {
  if (!v) return undefined;
  const t = new Date(v).getTime();
  return Number.isFinite(t) ? t / 1000 : undefined;
}

function matchedTerms(m: unknown): string[] {
  if (Array.isArray(m)) return m.map(String);
  if (m && typeof m === "object") return Object.entries(m as Record<string, unknown>).map(([k, v]) => (v === true ? k : `${k}: ${String(v)}`));
  return [];
}

function parsedTerms(p: SearchResponse["parsed"]): string[] {
  if (!p) return [];
  if (typeof p === "string") return [p];
  return Object.entries(p)
    .filter(([, v]) => v !== null && v !== undefined && v !== "" && !(Array.isArray(v) && v.length === 0))
    .map(([k, v]) => `${k.replace(/_/g, " ")}: ${Array.isArray(v) ? v.join(", ") : typeof v === "object" ? JSON.stringify(v) : String(v)}`);
}

export default function SearchPage() {
  const [mode, setMode] = useState<"text" | "photo">("text");
  // Search by photo is logged and limited to operators; a viewer searches by description only.
  const { canAct: canPhoto } = useSession();

  return (
    <div className="page">
      <SearchTabs />
      <PageHeader
        title="Search"
        sub={mode === "text" ? "Describe a person in plain words. Results are ranked tracklets, one crop per sighting." : "Find tracklets that look like a person in a photo. Faces are hidden and the search is logged."}
      />
      <div className="seg seg-wrap" role="group" aria-label="Search method">
        <button type="button" aria-pressed={mode === "text"} onClick={() => setMode("text")}>
          By description
        </button>
        {canPhoto ? (
          <button type="button" aria-pressed={mode === "photo"} onClick={() => setMode("photo")}>
            By photo
          </button>
        ) : null}
      </div>
      {mode === "photo" && canPhoto ? <PhotoSearch /> : null}
      {mode === "text" ? <DescriptionSearch /> : null}
    </div>
  );
}

function DescriptionSearch() {
  const { cameras, cameraName } = useSite();
  const navigate = useNavigate();
  const [query, setQuery] = useState("");
  const [camera, setCamera] = useState("");
  const [from, setFrom] = useState("");
  const [to, setTo] = useState("");
  const [res, setRes] = useState<SearchResponse | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState(false);

  const run = async (e?: React.FormEvent) => {
    e?.preventDefault();
    if (!query.trim()) return;
    setLoading(true);
    setError(null);
    try {
      setRes(await api.search({ query: query.trim(), camera_id: camera || undefined, ts_from: toTs(from), ts_to: toTs(to), k: 48 }));
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setLoading(false);
    }
  };

  const parsed = res ? parsedTerms(res.parsed) : [];

  return (
    <>
      <form className="search-form" onSubmit={run}>
        <label className="field grow">
          <span>Description</span>
          <input value={query} onChange={(e) => setQuery(e.target.value)} placeholder="Woman in a white shalwar kameez carrying a black backpack" />
        </label>
        <label className="field">
          <span>Camera</span>
          <select value={camera} onChange={(e) => setCamera(e.target.value)}>
            <option value="">All cameras</option>
            {(cameras.data ?? []).map((c) => (
              <option key={c.camera_id} value={c.camera_id}>
                {c.name}
              </option>
            ))}
          </select>
        </label>
        <label className="field">
          <span>From</span>
          <input type="datetime-local" value={from} onChange={(e) => setFrom(e.target.value)} />
        </label>
        <label className="field">
          <span>To</span>
          <input type="datetime-local" value={to} onChange={(e) => setTo(e.target.value)} />
        </label>
        <button type="submit" className="btn btn-primary" disabled={loading || !query.trim()}>
          {loading ? "Searching" : "Search"}
        </button>
      </form>

      {error ? <ErrorNote message={error} onRetry={() => run()} /> : null}
      {loading && !res ? <Loading label="Searching tracklets" /> : null}
      {res ? (
        <>
          {parsed.length > 0 ? (
            <div className="parsed">
              <span className="muted small">Understood as</span>
              {parsed.map((p) => (
                <span key={p} className="chip-plain">
                  {p}
                </span>
              ))}
            </div>
          ) : null}
          {res.results.length === 0 ? (
            <Empty title="No sightings match this description.">Try fewer details, a wider time range, or all cameras.</Empty>
          ) : (
            <div className="results">
              {res.results.map((r) => (
                <article
                  key={r.tracklet_id}
                  className={`result${r.global_id ? " clickable" : ""}`}
                  onClick={() => r.global_id && navigate(`/people/${encodeURIComponent(r.global_id)}`)}
                >
                  <Thumb refId={r.thumb_ref} alt={`Sighting on ${cameraName(r.camera_id)}`} className="thumb-result" />
                  <div className="result-body">
                    <div className="result-top">
                      <GidChip gid={r.global_id} />
                      <span className="score num" title="Match score">
                        {fmtPct(r.score)}
                      </span>
                    </div>
                    <span className="small">{cameraName(r.camera_id)}</span>
                    <span className="small muted num">{fmtDateTime(r.ts)}</span>
                    <div className="terms">
                      {matchedTerms(r.matched).map((t) => (
                        <span key={t} className="term">
                          {t}
                        </span>
                      ))}
                    </div>
                  </div>
                </article>
              ))}
            </div>
          )}
        </>
      ) : !loading && !error ? (
        <Empty title="Start with a description.">Clothing colours, carried items and the time of day give the best results.</Empty>
      ) : null}
    </>
  );
}
