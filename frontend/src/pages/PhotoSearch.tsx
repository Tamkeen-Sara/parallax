import { useEffect, useRef, useState } from "react";
import { Link } from "react-router-dom";
import { api, type ImageSearchResponse } from "../api";
import { useSite } from "../cameras";
import { ClipPlayer, ErrorNote, GidChip, Loading, Thumb } from "../components/ui";
import { fmtDateTime, fmtPct, toTs } from "../util";

const MIN_REASON = 15;

// Search by example: the operator gives a photo, a reason and a time window. Face recognition is an
// allowed identity channel on this platform, so faces are used by default; an operator can still ask
// to hide the face for one search. Every search writes to the audit log, and this panel says so up front.
export default function PhotoSearch() {
  const { cameras, cameraName, cameraFilter } = useSite();
  const input = useRef<HTMLInputElement>(null);
  const [file, setFile] = useState<File | null>(null);
  const [preview, setPreview] = useState<string | null>(null);
  const [reason, setReason] = useState("");
  const [mask, setMask] = useState(false);
  const [from, setFrom] = useState("");
  const [to, setTo] = useState("");
  const [picked, setPicked] = useState<string[]>(cameraFilter ? [cameraFilter] : []);
  // Follows the header's shared camera filter, so a choice made there carries over here too.
  useEffect(() => setPicked(cameraFilter ? [cameraFilter] : []), [cameraFilter]);
  const [res, setRes] = useState<ImageSearchResponse | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState(false);
  const [over, setOver] = useState(false);
  const [watching, setWatching] = useState<{ tracklet_id: string; caption: string } | null>(null);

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
    setLoading(true);
    setError(null);
    try {
      setRes(await api.searchByImage({ photo: file, reason: reason.trim(), ts_from: tsFrom, ts_to: tsTo, camera_ids: picked, mask_faces: mask }));
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setLoading(false);
    }
  };

  const toggle = (id: string) => setPicked((p) => (p.includes(id) ? p.filter((x) => x !== id) : [...p, id]));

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
