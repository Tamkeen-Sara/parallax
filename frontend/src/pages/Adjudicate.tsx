import { useCallback, useEffect, useLayoutEffect, useState } from "react";
import { annotate, type Disagreement, type StudySummary } from "../api";
import { Strip, nice, pairFacts } from "./Review";

// The adjudicator's screen: items two annotators labelled differently, with the evidence and no
// model opinion. Choosing a label settles the item for good. Click a label or use the arrow keys.

export default function AdjudicatePage() {
  const [studies, setStudies] = useState<StudySummary[] | null>(null);
  const [studyId, setStudyId] = useState("");
  const [items, setItems] = useState<Disagreement[] | null>(null);
  const [choice, setChoice] = useState(0);
  const [frame, setFrame] = useState(0);
  const [playing, setPlaying] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    annotate
      .studies()
      .then((s) => {
        setStudies(s);
        if (s[0]) setStudyId(s[0].study_id);
      })
      .catch((e) => setError(String(e.message ?? e)));
  }, []);

  const load = useCallback(async () => {
    if (!studyId) return;
    try {
      setItems(await annotate.disagreements(studyId));
      setChoice(0);
      setFrame(0);
      setPlaying(false);
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    }
  }, [studyId]);

  useEffect(() => {
    void load();
  }, [load]);

  useEffect(() => {
    if (!playing) return;
    const t = setInterval(() => setFrame((f) => f + 1), 400);
    return () => clearInterval(t);
  }, [playing]);

  const item = items?.[0];
  const space = item?.label_space ?? [];

  const save = useCallback(async () => {
    if (!item || !space[choice]) return;
    try {
      await annotate.adjudicate({ study_id: studyId, item_id: item.item_id, final_label: space[choice] });
      await load();
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    }
  }, [item, space, choice, studyId, load]);

  // Before the new item is shown, so a key always acts on the item on the screen (as on the review page).
  useLayoutEffect(() => {
    function onKey(e: KeyboardEvent) {
      const tag = (e.target as HTMLElement | null)?.tagName;
      if (tag === "INPUT" || tag === "SELECT" || tag === "TEXTAREA" || !item) return;
      const n = space.length;
      if (e.key === "ArrowDown" && n) {
        e.preventDefault();
        setChoice((c) => (c + 1) % n);
      } else if (e.key === "ArrowUp" && n) {
        e.preventDefault();
        setChoice((c) => (c - 1 + n) % n);
      } else if (e.key === "ArrowLeft") setFrame((f) => f - 1);
      else if (e.key === "ArrowRight") setFrame((f) => f + 1);
      else if (e.key === " ") {
        e.preventDefault();
        setPlaying((p) => !p);
      } else if (e.key === "Enter") void save();
      else if (/^[1-9]$/.test(e.key) && n) setChoice(Math.min(n - 1, Number(e.key) - 1));
    }
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [item, space.length, save]);

  const groups: string[][] = [];
  const clips: (string | undefined)[] = [];
  for (const m of item?.media ?? []) {
    const k = item?.view === "identity_pair" ? (m.track ?? 0) : 0;
    if (m.kind === "clip") clips[k] = m.url;
    else (groups[k] ??= []).push(m.url);
  }
  for (let i = 0; i < clips.length; i++) groups[i] ??= [];
  for (let i = 0; i < groups.length; i++) groups[i] ??= [];

  return (
    <div className="page">
      <header className="page-hero">
        <p className="eyebrow">Adjudication</p>
        <h1>Settle disagreements</h1>
        <p className="muted">
          Each item here was labelled differently by two annotators. You see the evidence only, not the model&apos;s opinion. Your label is final.
        </p>
      </header>
      {error ? <p className="form-error">{error}</p> : null}
      {studies && studies.length > 1 ? (
        <select value={studyId} onChange={(e) => setStudyId(e.target.value)} aria-label="Study">
          {studies.map((s) => (
            <option key={s.study_id} value={s.study_id}>
              {s.tasks.join(", ")}
            </option>
          ))}
        </select>
      ) : null}
      {studies && studies.length === 0 ? <p className="muted">No study is open yet.</p> : null}
      {items && items.length === 0 ? <p className="empty">No open disagreements. Nothing is waiting for you.</p> : null}
      {item ? (
        <div className="review-grid">
          <section className="review-item" aria-label="Evidence">
            <p className="muted">
              {items?.length} left. {item.reason === "unsure" ? "An annotator was not sure." : "The annotators disagreed."} They chose:{" "}
              <strong>{item.labels.map((l) => (l === "unsure" ? "Not sure" : nice(l))).join(" and ")}</strong>.
            </p>
            <div className={`review-media-row view-${item.view}`}>
              {groups.map((urls, k) => (
                <Strip
                  key={k}
                  urls={urls}
                  clipUrl={clips[k]}
                  closeUps={item.view === "identity_pair"}
                  frame={frame}
                  playing={playing}
                  onToggle={() => setPlaying((p) => !p)}
                  caption={item.view === "identity_pair" ? (k === 0 ? "First tracklet" : "Second tracklet") : "Evidence"}
                />
              ))}
            </div>
            {item.view === "identity_pair" ? (
              <dl className="facts compact explained">
                {pairFacts(item.evidence).map((r) => (
                  <div key={r.name}>
                    <dt>{r.name}</dt>
                    <dd className="num">{r.value}</dd>
                    <dd className="fact-help">{r.help}</dd>
                  </div>
                ))}
              </dl>
            ) : null}
          </section>
          <section className="review-decision" aria-label="Decision">
            <h2>Final label</h2>
            <ol className="label-list" role="listbox" aria-label="Labels">
              {space.map((l, i) => (
                <li key={l} role="option" aria-selected={i === choice} className={i === choice ? "chosen" : ""} onClick={() => setChoice(i)}>
                  <span className="key">{i + 1}</span> {nice(l)}
                </li>
              ))}
            </ol>
            <div className="decision-buttons">
              <button type="button" className="btn btn-primary" onClick={() => void save()}>
                <span className="key">Enter</span> Save {nice(space[choice] ?? "label")}
              </button>
            </div>
            <p className="muted small">Arrow keys or click to choose, Enter to save. Left and Right step, Space plays.</p>
          </section>
        </div>
      ) : null}
    </div>
  );
}
