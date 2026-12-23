import { useEffect, useRef, useState } from "react";
import { useNavigate, useSearchParams } from "react-router-dom";
import { api, type GroupedSearchResponse, type SearchResponse, type SearchSexFilter } from "../api";
import { useSite } from "../cameras";
import { Empty, ErrorNote, GidChip, Loading, PageHeader, Thumb } from "../components/ui";
import { fmtDateTime, fmtPct, toTs } from "../util";
import PhotoSearch from "./PhotoSearch";

// How the query was read, and whether the vision model's descriptions were searched.
function UnderstandingNote({ res }: { res: GroupedSearchResponse }) {
  const u = res.understanding!;
  const things = (u.things ?? []).map((g) => g[0]);
  const c = res.captions;
  return (
    <p className="small muted" role="status">
      {u.by === "word rules" ? `Read by the word rules: ${u.reason ?? "the reasoning model was not used"}.` : `Read by ${u.by}: sex ${u.sex === "any" ? "any" : u.sex}`}
      {u.by !== "word rules" && things.length ? `; looking for ${things.join(", ")}` : ""}
      {u.by !== "word rules" ? "." : ""}
      {c?.used ? ` Searched the vision model's descriptions of ${c.described} of ${c.of} sightings; the rest have not been described yet.` : ""}
    </p>
  );
}

function matchedTerms(m: unknown): string[] {
  if (Array.isArray(m)) return m.map(String);
  if (m && typeof m === "object") return Object.entries(m as Record<string, unknown>).map(([k, v]) => (v === true ? k : `${k}: ${String(v)}`));
  return [];
}

function sexNote(f: SearchSexFilter | undefined) {
  if (!f || !f.wanted) return null;
  const who = f.wanted === "female" ? "women" : "men";
  const parts: string[] = [];
  if (f.dropped) parts.push(`${f.dropped} removed by the attribute model`);
  if (f.vlm === "done" && f.vlm_dropped) parts.push(`${f.vlm_dropped} removed by the local vision model`);
  if (f.vlm && f.vlm.startsWith("failed")) parts.push("the vision model check failed");
  return (
    <p className="small muted" role="status">
      Showing {who}{parts.length ? ` (${parts.join(", ")})` : ""}. {f.note}
    </p>
  );
}

function parsedTerms(p: SearchResponse["parsed"]): string[] {
  if (!p) return [];
  if (typeof p === "string") return [p];
  return Object.entries(p)
    .filter(([, v]) => v !== null && v !== undefined && v !== "" && !(Array.isArray(v) && v.length === 0))
    .map(([k, v]) => `${k.replace(/_/g, " ")}: ${Array.isArray(v) ? v.join(", ") : typeof v === "object" ? JSON.stringify(v) : String(v)}`);
}

// Search by description. Search by photo is its own screen (/investigate/photo-search), since it is
// logged and limited to accounts that may act.
export default function SearchPage() {
  return (
    <div className="page">
      <PageHeader title="Search" sub="Describe a person in plain words. Results are ranked tracklets, one crop per sighting." />
      <DescriptionSearch />
    </div>
  );
}

export function PhotoSearchPage() {
  return (
    <div className="page">
      <PageHeader title="Photo search" sub="Find tracklets that look like a person in a photo. The search is logged, and you can choose to hide the face." />
      <PhotoSearch />
    </div>
  );
}

function DescriptionSearch() {
  const { cameras, cameraName, cameraFilter } = useSite();
  const navigate = useNavigate();
  // The query and its filters live in the URL, so following a result and then going back
  // restores the same search instead of a blank form: the browser's own back button becomes
  // the search page's back button.
  const [params, setParams] = useSearchParams();
  const [query, setQuery] = useState(params.get("q") ?? "");
  const [camera, setCamera] = useState(params.get("camera") ?? cameraFilter);
  useEffect(() => {
    if (!params.get("camera")) setCamera(cameraFilter);
  }, [cameraFilter]); // eslint-disable-line react-hooks/exhaustive-deps
  const [from, setFrom] = useState(params.get("from") ?? "");
  const [to, setTo] = useState(params.get("to") ?? "");
  const [res, setRes] = useState<SearchResponse | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState(false);

  const run = async (e?: React.FormEvent, q = query, cam = camera, f = from, t = to) => {
    e?.preventDefault();
    if (!q.trim()) return;
    setParams((p) => {
      const next = new URLSearchParams(p);
      next.set("q", q);
      cam ? next.set("camera", cam) : next.delete("camera");
      f ? next.set("from", f) : next.delete("from");
      t ? next.set("to", t) : next.delete("to");
      return next;
    }, { replace: true });
    setLoading(true);
    setError(null);
    try {
      setRes(await api.search({ query: q.trim(), camera_id: cam || undefined, ts_from: toTs(f), ts_to: toTs(t), k: 48 }));
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setLoading(false);
    }
  };

  // Restores results after coming back from a result's identity page, or on a shared link:
  // only once, and only when the URL already names a query this component did not just set itself.
  const restored = useRef(false);
  useEffect(() => {
    if (restored.current) return;
    restored.current = true;
    const q = params.get("q");
    if (q) void run(undefined, q, params.get("camera") ?? "", params.get("from") ?? "", params.get("to") ?? "");
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  const parsed = res ? parsedTerms(res.parsed) : [];

  return (
    <>
      <p className="muted small">
        Matches clothing, colours, things a person holds or carries, and the sex a query asks for (team decision DEC-11, v0.6). The local reasoning model reads the
        query, so "a woman", "a lady" or "a guy" narrows the results while "a person", "people" or "students" includes everyone; there is still no age attribute.
        The sex attribute uses the untuned default threshold, not one checked on a labelled validation split the way clothing attributes are, so it is less
        reliable, and the local vision model checks the best results.
      </p>
      <form className="search-form" onSubmit={run}>
        <label className="field grow">
          <span>Description</span>
          <input value={query} onChange={(e) => setQuery(e.target.value)} placeholder="A white shalwar kameez, carrying a black backpack" />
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
          {(res as GroupedSearchResponse).understanding ? <UnderstandingNote res={res as GroupedSearchResponse} /> : null}
          {res.name_match?.note ? <p className="small muted" role="status">{res.name_match.note}</p> : null}
          {sexNote((res as GroupedSearchResponse).sex_filter)}
          {res.results.length === 0 ? (
            res.name_match ? null : <Empty title="No sightings match this description.">Try fewer details, a wider time range, or all cameras.</Empty>
          ) : (
            <div className="results">
              {(res as GroupedSearchResponse).results.map((r) => (
                <article
                  key={r.tracklet_id}
                  className={`result${r.global_id ? " clickable" : ""}`}
                  onClick={() => r.global_id && navigate(`/investigate/people/${encodeURIComponent(r.global_id)}`)}
                >
                  <Thumb refId={r.thumb_ref} alt={`Sighting on ${cameraName(r.camera_id)}`} className="thumb-result" />
                  <div className="result-body">
                    <div className="result-top">
                      <GidChip gid={r.global_id} />
                      {r.name ? <span className="small">{r.name}{r.name_status === "inferred" ? " (inferred)" : ""}</span> : null}
                      <span className="score num" title="Match score">
                        {fmtPct(r.score)}
                      </span>
                    </div>
                    <span className="small">{cameraName(r.camera_id)}</span>
                    <span className="small muted num">{fmtDateTime(r.ts)}</span>
                    {r.caption ? <p className="small result-caption">{r.caption}</p> : null}
                    <div className="terms">
                      {matchedTerms(r.matched).map((t) => (
                        <span key={t} className="term">
                          {t}
                        </span>
                      ))}
                    </div>
                    {r.other_sightings && r.other_sightings.length > 0 ? (
                      <details className="small" onClick={(e) => e.stopPropagation()}>
                        <summary>
                          {r.other_sightings.length} more sighting{r.other_sightings.length === 1 ? "" : "s"} of this person
                        </summary>
                        <ul className="plain">
                          {r.other_sightings.map((s) => (
                            <li key={s.tracklet_id}>
                              {cameraName(s.camera_id)}, <span className="num">{fmtDateTime(s.ts)}</span>
                              {s.grouped_by === "similar look, same camera" ? (
                                <span className="muted"> (not identified; grouped by a similar look on the same camera)</span>
                              ) : null}
                            </li>
                          ))}
                        </ul>
                      </details>
                    ) : null}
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
