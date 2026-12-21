import { useEffect, useRef, useState } from "react";
import { Link, useSearchParams } from "react-router-dom";
import { api, type ImageSearchResponse } from "../api";
import { useSite } from "../cameras";
import { ClipPlayer, ErrorNote, GidChip, Loading, Thumb } from "../components/ui";
import { fmtDateTime, fmtPct, toTs } from "../util";

const MIN_REASON = 15;
const CACHE_KEY = "parallax-photo-search-results";

// The uploaded photo cannot survive a page reload or live in a URL, but everything else about a
// search can: the reason, time window, camera filter and face choice live in the URL (so going
// back from a result restores the form), and the last results list is cached for this tab so
// following a result's identity link and coming back shows it again without asking for the photo.
function cachedResults(): ImageSearchResponse | null {
  try {
    const raw = sessionStorage.getItem(CACHE_KEY);
    return raw ? (JSON.parse(raw) as ImageSearchResponse) : null;
  } catch {
    return null;
  }
}

export default function PhotoSearch() {
  const { cameras, cameraName, cameraFilter } = useSite();
  const input = useRef<HTMLInputElement>(null);
  const [params, setParams] = useSearchParams();
  const [file, setFile] = useState<File | null>(null);
  const [preview, setPreview] = useState<string | null>(null);
  const [reason, setReason] = useState(params.get("reason") ?? "");
  const [mask, setMask] = useState(params.get("mask") === "1");
  const [from, setFrom] = useState(params.get("from") ?? "");
  const [to, setTo] = useState(params.get("to") ?? "");
  const [picked, setPicked] = useState<string[]>(params.get("cams") ? params.get("cams")!.split(",").filter(Boolean) : cameraFilter ? [cameraFilter] : []);
  // Follows the header's shared camera filter, so a choice made there carries over here too, but
  // only before the operator has picked anything of their own or restored a previous search.
  useEffect(() => {
    if (!params.get("cams")) setPicked(cameraFilter ? [cameraFilter] : []);
  }, [cameraFilter]); // eslint-disable-line react-hooks/exhaustive-deps
  const [res, setRes] = useState<ImageSearchResponse | null>(() => cachedResults());
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState(false);
  const [over, setOver] = useState(false);
  const [watching, setWatching] = useState<{ tracklet_id: string; caption: string } | null>(null);

  const saveFields = (next: { reason: string; mask: boolean; from: string; to: string; picked: string[] }) => {
    setParams(
      (p) => {
        const n = new URLSearchParams(p);
        next.reason ? n.set("reason", next.reason) : n.delete("reason");
        next.mask ? n.set("mask", "1") : n.delete("mask");
        next.from ? n.set("from", next.from) : n.delete("from");
        next.to ? n.set("to", next.to) : n.delete("to");
        next.picked.length ? n.set("cams", next.picked.join(",")) : n.delete("cams");
        return n;
      },
      { replace: true },
    );
  };

  useEffect(() => {
    if (!file || typeof URL.createObjectURL !== "function") {
      setPreview(null);
      return;
    }
    const url = URL.createObjectURL(file);
    setPreview(url);
    return () => URL.revokeObjectURL(url);
  }, [file]);

  const take = (f: File | undefined | null) => {
    if (!f) return;
    if (!f.type.startsWith("image/")) {
      setError("Choose an image file (JPEG or PNG).");
      return;
    }
    setError(null);
    setFile(f);
  };

  const tsFrom = toTs(from);
  const tsTo = toTs(to);
  const reasonOk = reason.trim().length >= MIN_REASON;
  const windowOk = tsFrom !== undefined && tsTo !== undefined && tsTo > tsFrom;
  const ready = !!file && reasonOk && windowOk && !loading;

  const run = async (e?: React.FormEvent) => {
    e?.preventDefault();
    if (!file || !reasonOk || tsFrom === undefined || tsTo === undefined) return;
    saveFields({ reason, mask, from, to, picked });
    setLoading(true);
    setError(null);
    try {
      const out = await api.searchByImage({ photo: file, reason: reason.trim(), ts_from: tsFrom, ts_to: tsTo, camera_ids: picked, mask_faces: mask });
      setRes(out);
      try {
        sessionStorage.setItem(CACHE_KEY, JSON.stringify(out));
      } catch {
        // A full or disabled session store just means the next back navigation re-asks for a photo.
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setLoading(false);
    }
  };

  const toggle = (id: string) => {
    const next = picked.includes(id) ? picked.filter((x) => x !== id) : [...picked, id];
    setPicked(next);
    saveFields({ reason, mask, from, to, picked: next });
  };

  return (
    <section className="photo-search" aria-label="Search by photo">
      <div className="photo-note" role="note">
        <strong>{mask ? "Faces are hidden for this search." : "Faces are used in this search."}</strong>{" "}
        {mask
          ? "The head in your photo is blurred before it is compared, so only clothing and body shape are used."
          : "The whole photo is compared, including the face, which finds people more reliably (about 8 points of rank-1 in our test)."}{" "}
        Every search is written to the audit log with your name, your reason, whether faces were hidden, the time window and the results. The photo itself is not kept.
      </div>
      <form className="search-form photo-form" onSubmit={run}>
        <div
          className={`dropzone${over ? " over" : ""}${file ? " filled" : ""}`}
          onDragOver={(e) => {
            e.preventDefault();
            setOver(true);
          }}
          onDragLeave={() => setOver(false)}
          onDrop={(e) => {
            e.preventDefault();
            setOver(false);
            take(e.dataTransfer.files[0]);
          }}
        >
          {preview ? <img src={preview} alt="Your photo, shown here without the face blur" className="dropzone-preview" /> : null}
          <p className="small muted">{file ? file.name : "Drop a photo of a person here"}</p>
          <button type="button" className="btn btn-small" onClick={() => input.current?.click()}>
            {file ? "Choose another photo" : "Choose a photo"}
          </button>
          <input ref={input} type="file" accept="image/*" hidden aria-label="Photo file" onChange={(e) => take(e.target.files?.[0])} />
        </div>
        <label className="check photo-mask">
          <input type="checkbox" checked={mask} onChange={(e) => setMask(e.target.checked)} /> Hide faces in this photo
        </label>
        <div className="photo-fields">
          <label className="field grow">
            <span>Reason (required, written to the audit log)</span>
            <input value={reason} onChange={(e) => setReason(e.target.value)} placeholder="Lost property: bag left near the library" />
            <span className={`small ${reasonOk ? "muted" : ""}`}>{reasonOk ? "Reason recorded with the search." : `At least ${MIN_REASON} characters.`}</span>
          </label>
          <div className="photo-times">
            <label className="field">
              <span>From (required)</span>
              <input type="datetime-local" value={from} onChange={(e) => setFrom(e.target.value)} />
            </label>
            <label className="field">
              <span>To (required)</span>
              <input type="datetime-local" value={to} onChange={(e) => setTo(e.target.value)} />
            </label>
          </div>
          {(cameras.data ?? []).length > 0 ? (
            <fieldset className="photo-cameras">
              <legend className="small muted">Cameras (none selected means all)</legend>
              {(cameras.data ?? []).map((c) => (
                <label key={c.camera_id} className="check">
                  <input type="checkbox" checked={picked.includes(c.camera_id)} onChange={() => toggle(c.camera_id)} />
                  {c.name}
                </label>
              ))}
            </fieldset>
          ) : null}
          <button type="submit" className="btn btn-primary" disabled={!ready}>
            {loading ? "Searching" : "Search by photo"}
          </button>
        </div>
      </form>

      {error ? <ErrorNote message={error} onRetry={() => run()} /> : null}
      {loading && !res ? <Loading label="Comparing clothing and body shape" /> : null}
      {res ? (
        <>
          <p className="photo-meaning small muted">{res.score_meaning}</p>
          <p className="small muted">
            {res.results.length} of {res.searched_tracklets} tracklets in the window shown, most similar first. The identity chip is the Module 2 verdict for
            that tracklet, not a claim made by this search.
          </p>
          {res.results.length === 0 ? (
            <p className="muted">No tracklets were found in this time window and camera set.</p>
          ) : (
            <div className="results">
              {res.results.map((r) => (
                <article key={r.tracklet_id} className="result">
                  <Thumb refId={r.thumb_ref} alt={`Sighting on ${cameraName(r.camera_id)}`} className="thumb-result" />
                  <div className="result-body">
                    <div className="result-top">
                      <GidChip gid={r.module2_id} verdict={r.module2_verdict} />
                      <span className="score num" title="Visual similarity of clothing and body shape, not a probability">
                        {fmtPct(r.score)}
                      </span>
                    </div>
                    <span className="small">{cameraName(r.camera_id)}</span>
                    <span className="small muted num">{fmtDateTime(r.ts)}</span>
                    <button
                      type="button"
                      className="btn btn-small"
                      onClick={() => setWatching({ tracklet_id: r.tracklet_id, caption: `${cameraName(r.camera_id)}, ${fmtDateTime(r.ts)}` })}
                    >
                      Watch clip
                    </button>
                    {r.module2_id && r.module2_verdict === "known" ? (
                      <Link className="small" to={`/investigate/watchlist?add=${encodeURIComponent(r.module2_id)}&via=photo`}>
                        Add {r.module2_id} to the watchlist
                      </Link>
                    ) : null}
                  </div>
                </article>
              ))}
            </div>
          )}
        </>
      ) : null}
      {watching ? <ClipPlayer subject={{ tracklet_id: watching.tracklet_id }} caption={watching.caption} onClose={() => setWatching(null)} /> : null}
    </section>
  );
}
