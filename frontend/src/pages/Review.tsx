import { useCallback, useEffect, useRef, useState } from "react";
import { Link, useSearchParams } from "react-router-dom";
import { annotate, sessionToken, type ReviewItem, type StudySummary } from "../api";
import { useSession } from "../session";

// The annotation review screen (plan Task 2.3). It is fully keyboard driven, shows the position in
// the queue but never why an item is there, and never marks gold items. Faces arrive blurred from
// the server. Every key press and click is timed, so the server can leave idle pauses out.

type Action = "accepted" | "edited" | "rejected" | "unsure";

const LABEL_NAMES: Record<string, string> = {
  same: "Same person",
  different: "Different people",
  cannot_tell: "Cannot tell",
  bad_tracklet: "Bad tracklet (two people in one track)",
  normal: "Normal",
  unsure: "Unsure",
};
const nice = (s: string) => LABEL_NAMES[s] ?? s.replace(/_/g, " ");

function useAuthedImage(url: string | undefined): string | null {
  const [src, setSrc] = useState<string | null>(null);
  useEffect(() => {
    if (!url) return;
    let revoke: string | null = null;
    let live = true;
    const token = sessionToken();
    fetch(url, { headers: token ? { Authorization: `Bearer ${token}` } : {} })
      .then((r) => (r.ok ? r.blob() : Promise.reject(new Error(String(r.status)))))
      .then((b) => {
        if (!live) return;
        revoke = URL.createObjectURL(b);
        setSrc(revoke);
      })
      .catch(() => live && setSrc(null));
    return () => {
      live = false;
      if (revoke) URL.revokeObjectURL(revoke);
    };
  }, [url]);
  return src;
}

function Evidence({ url, caption }: { url?: string; caption: string }) {
  const src = useAuthedImage(url);
  return (
    <figure className="review-media">
      {src ? <img src={src} alt={`${caption}, face blurred`} /> : <div className="review-media-empty">No image for this item</div>}
      <figcaption>{caption}</figcaption>
    </figure>
  );
}

function Facts({ evidence, scene }: { evidence: Record<string, unknown>; scene: ReviewItem["scene"] }) {
  const rows = Object.entries(evidence).filter(([k]) => !k.startsWith("tracks[].attributes"));
  return (
    <dl className="facts compact">
      {scene.camera_id ? (
        <div>
          <dt>Camera</dt>
          <dd className="mono">{scene.camera_id}</dd>
        </div>
      ) : null}
      {scene.hour !== null && scene.hour !== undefined ? (
        <div>
          <dt>Hour</dt>
          <dd className="num">{String(scene.hour).padStart(2, "0")}:00</dd>
        </div>
      ) : null}
      {rows.map(([k, v]) => (
        <div key={k}>
          <dt>{k.replace("tracks[].", "track ").replace("pair.", "pair ").replace(/_/g, " ")}</dt>
          <dd className="num">{Array.isArray(v) ? v.map((x) => (typeof x === "number" ? x.toFixed(2) : String(x))).join(", ") : typeof v === "number" ? v.toFixed(3) : JSON.stringify(v)}</dd>
        </div>
      ))}
    </dl>
  );
}

const LEGEND: [string, string][] = [
  ["A", "Accept the proposal"],
  ["E", "Edit: choose another label (1 to 9, then Enter)"],
  ["R", "Reject the proposal"],
  ["U", "Unsure: send to an adjudicator"],
  ["Space", "Play or pause the clip"],
  ["J / K", "Step back or forward"],
  ["N", "Next item after a decision"],
  ["Z", "Undo your last decision"],
  ["?", "Show or hide these keys"],
];

export default function ReviewPage() {
  const { session, hasRole } = useSession();
  const [params] = useSearchParams();
  const [studies, setStudies] = useState<StudySummary[] | null>(null);
  const [studyId, setStudyId] = useState("");
  const [item, setItem] = useState<ReviewItem | null>(null);
  const [finished, setFinished] = useState(false);
  const [mode, setMode] = useState<"decide" | "edit" | "saved">("decide");
  const [choice, setChoice] = useState(0);
  const [text, setText] = useState("");
  const [frame, setFrame] = useState(0);
  const [playing, setPlaying] = useState(false);
  const [replays, setReplays] = useState(0);
  const [range, setRange] = useState<{ start_s: number; end_s: number } | null>(null);
  const [legend, setLegend] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [status, setStatus] = useState<string>("");
  const [elapsed, setElapsed] = useState(0);
  const shownAt = useRef(0);
  const events = useRef<number[]>([]);

  const mark = () => events.current.push(performance.now() - shownAt.current);

  useEffect(() => {
    if (!session || !hasRole("annotator")) return;
    annotate
      .studies()
      .then((s) => {
        setStudies(s);
        const wanted = params.get("study");
        const pick = s.find((x) => x.study_id === wanted) ?? s.find((x) => (x.done ?? 0) < x.items) ?? s[0];
        if (pick) setStudyId(pick.study_id);
      })
      .catch((e) => setError(String(e.message ?? e)));
  }, [session, hasRole, params]);

  const load = useCallback(async () => {
    if (!studyId) return;
    setError(null);
    try {
      const next = await annotate.next(studyId);
      if ("done" in next && next.done === true) {
        setItem(null);
        setFinished(true);
        return;
      }
      const it = next as ReviewItem;
      setItem(it);
      setFinished(false);
      setMode("decide");
      setChoice(Math.max(0, it.label_space.indexOf(it.proposal?.label ?? "")));
      setText(it.proposal?.label ?? "");
      setFrame(0);
      setPlaying(false);
      setReplays(0);
      const r = it.unit.refs[0] as { start_s?: number; end_s?: number };
      setRange(it.view === "event_clip" && r && r.end_s !== undefined ? { start_s: r.start_s ?? 0, end_s: r.end_s } : null);
      setStatus("");
      shownAt.current = performance.now();
      events.current = [0];
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    }
  }, [studyId]);

  useEffect(() => {
    void load();
  }, [load]);

  useEffect(() => {
    const t = setInterval(() => setElapsed((performance.now() - shownAt.current) / 1000), 500);
    return () => clearInterval(t);
  }, [item]);

  useEffect(() => {
    if (!playing || !item || item.media.length < 2) return;
    const t = setInterval(() => setFrame((f) => (f + 1) % item.media.length), 400);
    return () => clearInterval(t);
  }, [playing, item]);

  const decide = useCallback(
    async (action: Action, finalLabel?: string | null) => {
      if (!item || mode === "saved") return;
      mark();
      try {
        const r = await annotate.submit({
          study_id: item.study_id,
          item_id: item.item_id,
          action,
          final_label: finalLabel ?? null,
          event_times_ms: events.current,
          replays,
          ...(range ? { time_range: range } : {}),
        });
        setMode("saved");
        setStatus(`Saved: ${action}${finalLabel ? ` as ${nice(finalLabel)}` : ""}, ${r.seconds.toFixed(1)} s active. Press N for the next item or Z to undo.`);
      } catch (e) {
        setError(e instanceof Error ? e.message : String(e));
      }
    },
    [item, mode, replays, range],
  );

  const undo = useCallback(async () => {
    if (!studyId) return;
    try {
      await annotate.undo(studyId);
      await load();
      setStatus("Your last decision was undone.");
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    }
  }, [studyId, load]);

  useEffect(() => {
    function onKey(e: KeyboardEvent) {
      const typing = (e.target as HTMLElement)?.tagName === "TEXTAREA" || (e.target as HTMLElement)?.tagName === "INPUT";
      if (typing && e.key !== "Escape") return;
      if (!item && !(e.key === "z" || e.key === "Z")) return;
      mark();
      const k = e.key.length === 1 ? e.key.toLowerCase() : e.key;
      const space = item?.label_space ?? [];
      if (k === "?") setLegend((v) => !v);
      else if (k === "z") void undo();
      else if (k === "n" && mode === "saved") void load();
      else if (k === " ") {
        e.preventDefault();
        setPlaying((p) => {
          if (!p) setReplays((r) => r + 1);
          return !p;
        });
      } else if (k === "j") setFrame((f) => Math.max(0, f - 1));
      else if (k === "k") setFrame((f) => Math.min((item?.media.length ?? 1) - 1, f + 1));
      else if (mode === "edit" && /^[1-9]$/.test(k)) setChoice(Math.min(space.length - 1, Number(k) - 1));
      else if (mode === "edit" && k === "Enter") {
        const label = item?.view === "description" ? text : space[choice];
        if (label) void decide(item?.proposal && label === item.proposal.label ? "accepted" : "edited", label);
      } else if (k === "Escape") setMode("decide");
      else if (k === "a" && item?.proposal && mode === "decide") void decide("accepted");
      else if (k === "e" && mode === "decide") setMode("edit");
      else if (k === "r" && item?.proposal && mode === "decide") void decide("rejected");
      else if (k === "u" && mode === "decide") void decide("unsure");
    }
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [item, mode, choice, text, decide, undo, load]);

  if (!session) {
    return (
      <div className="page narrow">
        <h1>Review</h1>
        <p className="muted">
          <Link to="/signin?next=/review">Sign in</Link> with your annotator pseudonym to start reviewing.
        </p>
      </div>
    );
  }
  if (!hasRole("annotator")) {
    return (
      <div className="page narrow">
        <h1>Review</h1>
        <p className="muted">Your account has no annotator role. Ask an administrator to add it.</p>
      </div>
    );
  }

  const space = item?.label_space ?? [];
  const media = item?.media ?? [];

  return (
    <div className="page review" onMouseDown={mark}>
      <header className="review-head">
        <h1>Review</h1>
        {studies && studies.length > 1 ? (
          <select value={studyId} onChange={(e) => setStudyId(e.target.value)} aria-label="Study">
            {studies.map((s) => (
              <option key={s.study_id} value={s.study_id}>
                {s.tasks.join(", ")}
              </option>
            ))}
          </select>
        ) : null}
        {item ? (
          <div className="review-counter" aria-live="polite">
            <span>
              Item <span className="num">{item.completed + 1}</span> of <span className="num">{item.total}</span>
            </span>
            <span className="muted">
              Time on this item <span className="num">{Math.floor(elapsed)} s</span>
            </span>
          </div>
        ) : null}
        <button type="button" className="btn btn-quiet" onClick={() => setLegend((v) => !v)} aria-expanded={legend}>
          {legend ? "Hide keys" : "Show keys"}
        </button>
      </header>

      {error ? (
        <p className="form-error" role="alert">
          {error} Reload the page; your saved decisions are kept.
        </p>
      ) : null}
      {studies && studies.length === 0 ? <p className="muted">You have no study assigned yet. An administrator assigns studies.</p> : null}
      {finished ? <p className="empty">Your share of this study is done. Thank you. Press Z if you need to undo the last decision.</p> : null}
      {!item && !finished && studies && studies.length > 0 && !error ? <p className="muted">Loading the next item.</p> : null}

      {item ? (
        <div className="review-grid">
          <section className="review-item" aria-label="Item">
            <div className={`review-media-row view-${item.view}`}>
              {item.view === "identity_pair" ? (
                <>
                  <Evidence url={media[0]?.url} caption="First tracklet" />
                  <Evidence url={media[1]?.url} caption="Second tracklet" />
                </>
              ) : (
                <Evidence url={media[frame]?.url} caption={media.length > 1 ? `Frame ${frame + 1} of ${media.length}${playing ? ", playing" : ""}` : "Evidence"} />
              )}
            </div>
            {item.view === "event_clip" && range ? (
              <div className="range-adjust" aria-label="Event range">
                <label>
                  <span>Start (s)</span>
                  <input type="number" step="0.1" min={0} value={range.start_s} onChange={(e) => setRange({ ...range, start_s: Number(e.target.value) })} />
                </label>
                <label>
                  <span>End (s)</span>
                  <input type="number" step="0.1" min={0} value={range.end_s} onChange={(e) => setRange({ ...range, end_s: Number(e.target.value) })} />
                </label>
              </div>
            ) : null}
            <Facts evidence={item.evidence} scene={item.scene} />
          </section>

          <section className="review-decision" aria-label="Decision">
            {item.proposal ? (
              <div className="proposal">
                <h2>Proposal</h2>
                <p className="proposal-label">{nice(item.proposal.label)}</p>
                <p>{item.proposal.reason || "No reason was given."}</p>
                <p className="muted">Confidence {Math.round(item.proposal.confidence * 100)} percent</p>
                {item.judge ? (
                  <p className="judge">
                    <span className="topbar-label">Judge</span> {item.judge.verdict}. {item.judge.reason}
                  </p>
                ) : null}
              </div>
            ) : (
              <div className="proposal">
                <h2>Your label</h2>
                <p className="muted">Choose the label from the evidence. Press E, pick a number, then Enter.</p>
              </div>
            )}

            {item.view === "description" ? (
              <label className="form-stack">
                <span>Description</span>
                <textarea rows={4} value={text} onChange={(e) => setText(e.target.value)} onFocus={() => setMode("edit")} />
                <span className="muted">Check it does not contradict the clothing listed in the evidence. Press Enter in edit mode to save.</span>
              </label>
            ) : (
              <ol className={`label-list${mode === "edit" ? " editing" : ""}`} aria-label="Labels">
                {space.map((l, i) => (
                  <li key={l} className={mode === "edit" && i === choice ? "chosen" : ""}>
                    <span className="key">{i + 1}</span> {nice(l)}
                  </li>
                ))}
              </ol>
            )}

            <div className="decision-buttons">
              <button type="button" className="btn btn-primary" disabled={!item.proposal || mode !== "decide"} onClick={() => void decide("accepted")}>
                <span className="key">A</span> Accept
              </button>
              <button type="button" className="btn" disabled={mode === "saved"} onClick={() => setMode("edit")}>
                <span className="key">E</span> Edit
              </button>
              <button type="button" className="btn" disabled={!item.proposal || mode !== "decide"} onClick={() => void decide("rejected")}>
                <span className="key">R</span> Reject
              </button>
              <button type="button" className="btn" disabled={mode === "saved"} onClick={() => void decide("unsure")}>
                <span className="key">U</span> Unsure
              </button>
            </div>
            {mode === "edit" && item.view !== "description" ? (
              <p className="muted">
                Chosen: <strong>{nice(space[choice] ?? "")}</strong>. Press Enter to save or Escape to go back.
              </p>
            ) : null}
            <p className="review-status" role="status">
              {status}
            </p>
          </section>
        </div>
      ) : null}

      {legend ? (
        <aside className="key-legend" aria-label="Keyboard keys">
          {LEGEND.map(([k, v]) => (
            <div key={k}>
              <span className="key">{k}</span> {v}
            </div>
          ))}
        </aside>
      ) : null}
    </div>
  );
}
