import { useCallback, useEffect, useLayoutEffect, useRef, useState } from "react";
import { Link, useSearchParams } from "react-router-dom";
import { annotate, sessionToken, type ReviewItem, type StudySummary } from "../api";
import { useSession } from "../session";

// The annotation review screen (plan Task 2.3), kept deliberately small. There is one list of
// choices: the labels, then "Not sure". The machine's proposal is highlighted when there is one, so
// pressing Enter accepts it and moving Up or Down and pressing Enter changes it. The mouse does the
// same with a click, and Tab walks through the buttons. After a decision the next item opens at once.
// It shows the position in the queue but never why an item is there, and never marks gold items.
// Every key press and click is timed, so the server can leave idle pauses out.

type Action = "accepted" | "edited" | "rejected" | "unsure";
const UNSURE = "__unsure__";

const clipVideos = () => Array.from(document.querySelectorAll<HTMLVideoElement>("video.clip"));
const systemNote = (item: ReviewItem, k: number) => {
  const s = item.system_labels?.find((x) => x.track === k);
  if (!s) return undefined;
  return s.id ? `System label: ${s.id} (${s.verdict ?? "decided"})` : `System label: none yet (${s.verdict ?? "undecided"})`;
};

const LABEL_NAMES: Record<string, string> = {
  same: "Same person",
  different: "Different people",
  cannot_tell: "Cannot tell",
  bad_tracklet: "Bad tracklet (two people in one track)",
  not_a_person: "Not a person (an object on one or both sides)",
  normal: "Normal",
  unsure: "Unsure",
};
export const nice = (s: string) => LABEL_NAMES[s] ?? s.replace(/_/g, " ");

// Loads every image of a strip once, so playing does not flicker.
function useAuthedImages(urls: string[]): (string | null)[] {
  const key = urls.join("|");
  const [srcs, setSrcs] = useState<(string | null)[]>([]);
  useEffect(() => {
    let live = true;
    const made: string[] = [];
    const token = sessionToken();
    setSrcs(urls.map(() => null));
    urls.forEach((url, i) => {
      fetch(url, { headers: token ? { Authorization: `Bearer ${token}` } : {} })
        .then((r) => (r.ok ? r.blob() : Promise.reject(new Error(String(r.status)))))
        .then((b) => {
          const u = URL.createObjectURL(b);
          made.push(u);
          if (live) setSrcs((s) => s.map((x, j) => (j === i ? u : x)));
        })
        .catch(() => undefined);
    });
    return () => {
      live = false;
      made.forEach((u) => URL.revokeObjectURL(u));
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [key]);
  return srcs;
}

export function Strip({ urls, clipUrl, frame, caption, note, playing, onToggle, closeUps = false }: { urls: string[]; clipUrl?: string; frame: number; caption: string; note?: string; playing: boolean; onToggle: () => void; closeUps?: boolean }) {
  const [clipFailed, setClipFailed] = useState(false);
  const useClip = !!clipUrl && !clipFailed;
  const srcs = useAuthedImages(useClip && !closeUps ? [] : urls);
  const n = urls.length;
  const i = n ? ((frame % n) + n) % n : 0;
  const src = srcs[i] ?? srcs.find((s) => s) ?? null;
  if (useClip)
    return (
      <figure className="review-media">
        <video className="clip" src={clipUrl} autoPlay loop muted playsInline controls onError={() => setClipFailed(true)} aria-label={caption} />
        {closeUps && n > 0 ? (
          // In a wide outdoor view a person is a few pixels tall, so their photos sit under the video.
          <div className="close-ups" role="group" aria-label={`Close-ups, ${caption}`}>
            {srcs.map((s, k) => (s ? <img key={k} src={s} alt={`Close-up ${k + 1} of ${n}`} /> : <span key={k} className="close-up-wait" />))}
          </div>
        ) : null}
        <figcaption>
          {caption}
          {note ? <span className="muted"> {note}</span> : null}
        </figcaption>
      </figure>
    );
  return (
    <figure className="review-media">
      {n === 0 ? (
        <div className="review-media-empty">No image for this item</div>
      ) : (
        <button type="button" className="review-media-button" onClick={onToggle} aria-label={n > 1 ? (playing ? "Pause" : "Play") : "Evidence image"}>
          {src ? <img src={src} alt={caption} /> : <div className="review-media-empty">Loading</div>}
          {n > 1 ? <span className="play-badge">{playing ? "Pause" : "Play"}</span> : null}
        </button>
      )}
      <figcaption>
        {caption}
        {n > 1 ? <span className="muted num"> {i + 1} of {n}</span> : null}
        {note ? <span className="muted"> {note}</span> : null}
      </figcaption>
    </figure>
  );
}

const fmtGap = (s: number) => (s < 60 ? `${Math.round(s)} s` : s < 3600 ? `${Math.floor(s / 60)} min ${Math.round(s % 60)} s` : `${(s / 3600).toFixed(1)} h`);

// Plain language for the numbers behind a pair of tracklets, so a reviewer knows what each one says.
export function pairFacts(ev: Record<string, unknown>): { name: string; value: string; help: string }[] {
  const rows: { name: string; value: string; help: string }[] = [];
  const sim = ev["pair.similarity"];
  if (typeof sim === "number")
    rows.push({
      name: "How alike they look",
      value: sim.toFixed(2),
      help: "The model's appearance match, from 0 to 1. Higher means the clothes and build look more alike. It is the model's opinion, not a fact.",
    });
  const gap = ev["pair.gap_s"];
  if (typeof gap === "number")
    rows.push({
      name: "Time between the two sightings",
      value: gap === 0 ? "They overlap" : fmtGap(gap),
      help: "How long after the first track ended the second one began. A short gap on far apart cameras would need an impossibly fast walk.",
    });
  if (typeof ev["pair.same_camera"] === "boolean")
    rows.push({
      name: "Same camera",
      value: ev["pair.same_camera"] ? "Yes" : "No",
      help: "On the same camera the two tracks are two separate visits. Across cameras the question is whether it is one person who walked between them.",
    });
  if (typeof ev["pair.co_occurring"] === "boolean")
    rows.push({
      name: "Visible at the same moment",
      value: ev["pair.co_occurring"] ? "Yes" : "No",
      help: "One person cannot be in two places at once. If both are on screen at the same time on different cameras, they are almost certainly two people.",
    });
  const cams = ev["tracks[].camera_id"];
  const durs = ev["tracks[].duration_s"];
  if (Array.isArray(cams))
    rows.push({
      name: "Cameras (first, second)",
      value: cams.map(String).join(", "),
      help: "Which camera recorded each tracklet.",
    });
  if (Array.isArray(durs))
    rows.push({
      name: "Length of each tracklet",
      value: durs.map((d) => `${Number(d).toFixed(1)} s`).join(", "),
      help: "Very short tracklets give little to compare, so be careful with Same on a few seconds of footage.",
    });
  return rows;
}

// A clip is judged by watching it. The numbers behind it are shown as a short summary, not as lists.
function clipFacts(ev: Record<string, unknown>): { name: string; value: string; help: string }[] {
  const nums = (k: string) => (Array.isArray(ev[k]) ? (ev[k] as unknown[]).map(Number).filter((x) => Number.isFinite(x)) : []);
  const dur = nums("tracks[].duration_s");
  const speed = nums("tracks[].median_speed_px_s");
  const stayed = dur.filter((d) => d > 0);
  const rows: { name: string; value: string; help: string }[] = [];
  if (dur.length)
    rows.push({ name: "People tracked in this clip", value: String(stayed.length), help: "Tracks that lasted long enough to follow. Watch the video to see who they are." });
  if (stayed.length)
    rows.push({ name: "Longest stay", value: `${Math.max(...stayed).toFixed(0)} s`, help: "How long the person who stayed longest was followed in this clip." });
  if (speed.length)
    rows.push({ name: "Fastest movement", value: `${Math.max(...speed).toFixed(1)} px per second`, help: "Median speed of the fastest track. Seated people are near zero, walking is tens and running is hundreds." });
  return rows;
}

function Facts({ item }: { item: ReviewItem }) {
  const { evidence, scene } = item;
  const rows =
    item.view === "identity_pair"
      ? pairFacts(evidence)
      : item.view === "event_clip"
        ? clipFacts(evidence)
        : Object.entries(evidence)
          .filter(([k]) => !k.startsWith("tracks[].attributes"))
          .map(([k, v]) => ({
            name: k.replace("tracks[].", "track ").replace("pair.", "").replace(/_/g, " "),
            value: Array.isArray(v) ? v.map((x) => (typeof x === "number" ? x.toFixed(2) : String(x))).join(", ") : typeof v === "number" ? v.toFixed(3) : JSON.stringify(v),
            help: "",
          }));
  return (
    <dl className="facts compact explained">
      {scene.camera_id && item.view !== "identity_pair" ? (
        <div>
          <dt>Camera</dt>
          <dd className="mono">{scene.camera_id}</dd>
        </div>
      ) : null}
      {scene.hour !== null && scene.hour !== undefined ? (
        <div>
          <dt>Hour of day</dt>
          <dd className="num">{String(scene.hour).padStart(2, "0")}:00</dd>
        </div>
      ) : null}
      {rows.map((r) => (
        <div key={r.name}>
          <dt>{r.name}</dt>
          <dd className="num">{r.value}</dd>
          {r.help ? <dd className="fact-help">{r.help}</dd> : null}
        </div>
      ))}
    </dl>
  );
}

const LEGEND: [string, string][] = [
  ["Up / Down", "Choose"],
  ["Enter", "Confirm and open the next item"],
  ["Left / Right", "Step through the footage"],
  ["Space", "Play or pause"],
  ["Tab", "Move between buttons"],
];

export default function ReviewPage() {
  const { session, hasRole } = useSession();
  const [params] = useSearchParams();
  const [studies, setStudies] = useState<StudySummary[] | null>(null);
  const [studyId, setStudyId] = useState("");
  const [item, setItem] = useState<ReviewItem | null>(null);
  const [finished, setFinished] = useState(false);
  const busy = useRef(false);
  const [choice, setChoice] = useState(0);
  const [text, setText] = useState("");
  const [frame, setFrame] = useState(0);
  const [playing, setPlaying] = useState(false);
  const [replays, setReplays] = useState(0);
  const [range, setRange] = useState<{ start_s: number; end_s: number } | null>(null);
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
      .then((all) => {
        // An administrator also sees studies given to other people; only those with items of one's own can be reviewed.
        const s = all.filter((x) => x.items > 0);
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
      setChoice(Math.max(0, it.label_space.indexOf(it.proposal?.label ?? "")));
      setText(it.proposal?.label ?? "");
      setFrame(0);
      setPlaying(false);
      setReplays(0);
      const r = it.unit.refs[0] as { start_s?: number; end_s?: number };
      setRange(it.view === "event_clip" && r && r.end_s !== undefined ? { start_s: r.start_s ?? 0, end_s: r.end_s } : null);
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
    const imgs = item?.media.filter((m) => m.kind === "image") ?? [];
    if (!playing || !item || clipVideos().length || !imgs.some((m, _, all) => all.filter((x) => (x.track ?? 0) === (m.track ?? 0)).length > 1)) return;
    const t = setInterval(() => setFrame((f) => f + 1), 400);
    return () => clearInterval(t);
  }, [playing, item]);

  // Records one decision and opens the next item straight away; the status line offers an undo.
  const decide = useCallback(
    async (action: Action, finalLabel?: string | null) => {
      if (!item || busy.current) return;
      busy.current = true;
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
        const said = action === "unsure" ? "Not sure" : nice(finalLabel ?? action);
        await load();
        setStatus(`Saved ${said} (${r.seconds.toFixed(1)} s). You can undo it.`);
      } catch (e) {
        setError(e instanceof Error ? e.message : String(e));
      } finally {
        busy.current = false;
      }
    },
    [item, replays, range, load],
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

  // Confirms the highlighted choice. The proposed label counts as an acceptance, any other as an edit.
  const confirm = useCallback(() => {
    if (!item) return;
    if (item.view !== "description" && choice >= item.label_space.length) return void decide("unsure");
    const label = item.view === "description" ? text.trim() : item.label_space[choice];
    if (label) void decide(item.proposal && label === item.proposal.label ? "accepted" : "edited", label);
  }, [item, text, choice, decide]);

  const togglePlay = useCallback(() => {
    const vids = clipVideos();
    if (vids.length) {
      const start = vids[0].paused;
      vids.forEach((v) => (start ? void v.play() : v.pause()));
      if (start) setReplays((r) => r + 1);
      return;
    }
    setPlaying((p) => {
      if (!p) setReplays((r) => r + 1);
      return !p;
    });
  }, []);

  const step = useCallback((dir: number) => {
    const vids = clipVideos();
    if (vids.length) vids.forEach((v) => (v.pause(), (v.currentTime = Math.max(0, v.currentTime + dir * 0.5))));
    else setFrame((f) => f + dir);
  }, []);

  // A layout effect runs before the new item is shown, so a key always acts on the item on the screen.
  // With an ordinary effect, a key pressed as the item appeared still went to the one before it.
  useLayoutEffect(() => {
    function onKey(e: KeyboardEvent) {
      const target = e.target as HTMLElement | null;
      const typing = target?.tagName === "TEXTAREA" || target?.tagName === "INPUT" || target?.tagName === "SELECT";
      if (typing) {
        // In the description box Enter adds a line, so Ctrl or Cmd plus Enter confirms.
        if (e.key === "Enter" && (e.ctrlKey || e.metaKey)) confirm();
        return;
      }
      // A focused button keeps its own Enter and Space behaviour, so Tab then Enter presses it.
      const onButton = target?.tagName === "BUTTON";
      if (e.ctrlKey || e.metaKey || e.altKey || !item) return;
      mark();
      const n = item.view === "description" ? 0 : item.label_space.length + 1;
      if (e.key === "ArrowDown" && n) {
        e.preventDefault();
        setChoice((c) => (c + 1) % n);
      } else if (e.key === "ArrowUp" && n) {
        e.preventDefault();
        setChoice((c) => (c - 1 + n) % n);
      } else if (e.key === "ArrowLeft") step(-1);
      else if (e.key === "ArrowRight") step(1);
      else if (e.key === " " && !onButton) {
        e.preventDefault();
        togglePlay();
      } else if (e.key === "Enter" && !onButton) confirm();
    }
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [item, confirm, togglePlay, step]);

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
  // Images grouped by tracklet: a pair has two groups, any other view one.
  const groups: string[][] = [];
  const clips: (string | undefined)[] = [];
  for (const m of item?.media ?? []) {
    const k = item?.view === "identity_pair" ? (m.track ?? 0) : 0;
    if (m.kind === "clip") clips[k] = m.url;
    else (groups[k] ??= []).push(m.url);
  }
  const hasClips = clips.some(Boolean);
  for (let i = 0; i < groups.length; i++) groups[i] ??= [];
  for (let i = 0; i < clips.length; i++) groups[i] ??= [];
  if (item?.view === "identity_pair") while (groups.length < 2) groups.push([]);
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
        {status ? (
          <button type="button" className="btn btn-quiet" onClick={() => void undo()}>
            Undo last
          </button>
        ) : null}
      </header>

      {error ? (
        <p className="form-error" role="alert">
          {error} Reload the page; your saved decisions are kept.
        </p>
      ) : null}
      {studies && studies.length === 0 ? <p className="muted">You have no study assigned yet. An administrator assigns studies.</p> : null}
      {finished ? <p className="empty">Your share of this study is done. Thank you. Use Undo last if you need to change the last decision.</p> : null}
      {!item && !finished && studies && studies.length > 0 && !error ? <p className="muted">Loading the next item.</p> : null}

      {item ? (
        <div className="review-grid">
          <section className="review-item" aria-label="Item">
            <div className={`review-media-row view-${item.view}`}>
              {groups.map((urls, k) => (
                <Strip
                  key={k}
                  urls={urls}
                  clipUrl={clips[k]}
                  closeUps={item.view === "identity_pair"}
                  frame={frame}
                  playing={playing}
                  onToggle={togglePlay}
                  note={systemNote(item, k)}
                  caption={item.view === "identity_pair" ? (k === 0 ? "First tracklet" : "Second tracklet") : "Evidence"}
                />
              ))}
            </div>
            {hasClips || groups.some((g) => g.length > 1) ? (
              <div className="player-controls" role="group" aria-label="Playback">
                <button type="button" className="btn btn-quiet" onClick={() => step(-1)} aria-label="Step back">
                  Back
                </button>
                <button type="button" className="btn" onClick={togglePlay}>
                  {playing || hasClips ? "Play or pause" : "Play"}
                </button>
                <button type="button" className="btn btn-quiet" onClick={() => step(1)} aria-label="Step forward">
                  Forward
                </button>
                <span className="muted small">
                  {hasClips ? "Orange box: the person to judge, shown only while they are in view. Grey boxes: other people." : "Plays the crops kept for each track, side by side."}
                </span>
              </div>
            ) : null}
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
            <Facts item={item} />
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
                <p className="muted">Choose from the evidence. Use Up and Down, or click, then press Enter.</p>
              </div>
            )}

            {item.view === "description" ? (
              <label className="form-stack">
                <span>Description</span>
                <textarea rows={4} value={text} onChange={(e) => setText(e.target.value)} />
                <span className="muted">Check it does not contradict the clothing listed in the evidence. Press Ctrl+Enter to confirm.</span>
              </label>
            ) : (
              <ol className="label-list" aria-label="Choices" role="listbox">
                {[...space, UNSURE].map((l, i) => (
                  <li
                    key={l}
                    role="option"
                    aria-selected={i === choice}
                    className={i === choice ? "chosen" : ""}
                    onClick={() => setChoice(i)}
                    onDoubleClick={() => {
                      setChoice(i);
                      void (l === UNSURE ? decide("unsure") : decide(item.proposal && l === item.proposal.label ? "accepted" : "edited", l));
                    }}
                  >
                    {l === UNSURE ? "Not sure (an adjudicator will decide)" : nice(l)}
                    {item.proposal && l === item.proposal.label ? <span className="muted small"> (proposed)</span> : null}
                  </li>
                ))}
              </ol>
            )}

            <div className="decision-buttons">
              <button type="button" className="btn btn-primary" disabled={item.view === "description" && !text.trim()} onClick={confirm}>
                Confirm
              </button>
              {item.view === "description" ? (
                <button type="button" className="btn" onClick={() => void decide("unsure")}>
                  Not sure
                </button>
              ) : null}
            </div>
            <p className="review-status" role="status">
              {status}
            </p>
          </section>
        </div>
      ) : null}

      <aside className="key-legend" aria-label="Keyboard keys">
        {LEGEND.map(([k, v]) => (
          <div key={k}>
            <span className="key">{k}</span> {v}
          </div>
        ))}
      </aside>
    </div>
  );
}
