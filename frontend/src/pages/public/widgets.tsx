import { useEffect, useRef, useState, type ReactNode } from "react";
import { prefersReducedMotion } from "../../motion";

// Animated pieces of the public home page. Each one shows a still, complete state when the
// system asks for reduced motion.

export function useInView<T extends HTMLElement>(threshold = 0.3): [React.RefObject<T>, boolean] {
  const ref = useRef<T>(null);
  const [seen, setSeen] = useState(false);
  useEffect(() => {
    const el = ref.current;
    if (!el) return;
    if (typeof IntersectionObserver === "undefined") {
      setSeen(true);
      return;
    }
    const io = new IntersectionObserver(([e]) => e.isIntersecting && (setSeen(true), io.disconnect()), { threshold });
    io.observe(el);
    return () => io.disconnect();
  }, [threshold]);
  return [ref, seen];
}

// A headline word that changes every few seconds, sliding up.
export function RotatingWord({ words, interval = 2600 }: { words: string[]; interval?: number }) {
  const [i, setI] = useState(0);
  useEffect(() => {
    if (prefersReducedMotion()) return;
    const t = setInterval(() => setI((x) => (x + 1) % words.length), interval);
    return () => clearInterval(t);
  }, [words.length, interval]);
  return (
    <span className="lp-rotator" aria-live="off">
      <span key={i} className="lp-rotator-word">
        {words[i]}
      </span>
      <span className="lp-sr">{words.join(", ")}</span>
    </span>
  );
}

// A number that counts up once it scrolls into view.
export function CountUp({ to, decimals = 0, suffix = "", duration = 1400 }: { to: number; decimals?: number; suffix?: string; duration?: number }) {
  const [ref, seen] = useInView<HTMLSpanElement>(0.6);
  const [v, setV] = useState(0);
  useEffect(() => {
    if (!seen) return;
    if (prefersReducedMotion()) {
      setV(to);
      return;
    }
    const start = performance.now();
    let raf = 0;
    const tick = (now: number) => {
      const p = Math.min(1, (now - start) / duration);
      setV(to * (1 - Math.pow(1 - p, 3)));
      if (p < 1) raf = requestAnimationFrame(tick);
    };
    raf = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(raf);
  }, [seen, to, duration]);
  return (
    <span ref={ref} className="num">
      {v.toFixed(decimals)}
      {suffix}
    </span>
  );
}

// An endless horizontal strip. The items are rendered twice so the loop is seamless.
export function Marquee({ items }: { items: string[] }) {
  return (
    <div className="lp-marquee" aria-label={items.join(", ")}>
      <div className="lp-marquee-track" aria-hidden="true">
        {[...items, ...items].map((x, i) => (
          <span key={i} className="lp-marquee-item">
            {x}
          </span>
        ))}
      </div>
    </div>
  );
}

const MOCK_SENTENCES = [
  { text: "Tracklet cam02:14 shows a person falling at 10:42:07 and staying low for 11 s.", cite: "C1" },
  { text: "The fall model and the vision model agree on the class.", cite: "C2" },
  { text: "The person is P17, seen at the gate 6 minutes earlier.", cite: "C4" },
];

// A working miniature of the console: tracked people move on four cameras, an alert arrives,
// and the agent writes a cited explanation one sentence at a time. It loops.
export function ConsoleMock() {
  const still = prefersReducedMotion();
  const [step, setStep] = useState(still ? 6 : 0);
  useEffect(() => {
    if (still) return;
    const t = setInterval(() => setStep((s) => (s + 1) % 9), 1300);
    return () => clearInterval(t);
  }, [still]);
  const alert = step >= 1;
  const shown = Math.max(0, Math.min(3, step - 2));
  return (
    <div className="lp-mock" role="img" aria-label="The Parallax console: four camera tiles with tracked people, a fall alert, and the agent's cited explanation">
      <div className="lp-mock-bar">
        <span className="lp-dot" />
        <span className="lp-dot" />
        <span className="lp-dot" />
        <span className="lp-mock-title">Live · campus · 4 cameras</span>
      </div>
      <div className="lp-mock-body">
        <div className="lp-tiles">
          {["Gate", "Corridor 3", "Library", "Lawn"].map((name, i) => (
            <div key={name} className={`lp-tile${i === 1 && alert ? " lp-tile-alert" : ""}`}>
              <span className={`lp-person p${i}`}>
                <span className="lp-id">{["P17", "P17", "P4", "P9"][i]}</span>
              </span>
              {i === 2 ? (
                <span className="lp-person p4">
                  <span className="lp-id">P22</span>
                </span>
              ) : null}
              <span className="lp-tile-name">{name}</span>
            </div>
          ))}
        </div>
        <div className="lp-side">
          <div className={`lp-alert${alert ? " in" : ""}`}>
            <span className="lp-sev">High</span>
            <div>
              <strong>Fall</strong>
              <div className="lp-muted">Corridor 3 · confirmed at Tier 2</div>
            </div>
          </div>
          <div className="lp-case">
            <div className="lp-case-head">Agent case · cited</div>
            {MOCK_SENTENCES.map((s, i) => (
              <p key={s.cite} className={`lp-sentence${i < shown ? " in" : ""}`}>
                {s.text} <span className="lp-cite">{s.cite}</span>
              </p>
            ))}
            <div className={`lp-verdict${shown >= 3 ? " in" : ""}`}>Verdict: abnormal, high severity</div>
          </div>
        </div>
      </div>
    </div>
  );
}

export interface Tab {
  key: string;
  label: string;
  title: string;
  text: string;
  points: string[];
  visual: ReactNode;
}

// Tabs that advance by themselves, with a progress line; a click takes over.
export function AutoTabs({ tabs, interval = 6000 }: { tabs: Tab[]; interval?: number }) {
  const [i, setI] = useState(0);
  const [manual, setManual] = useState(prefersReducedMotion());
  const [ref, seen] = useInView<HTMLDivElement>(0.25);
  useEffect(() => {
    if (manual || !seen) return;
    const t = setTimeout(() => setI((x) => (x + 1) % tabs.length), interval);
    return () => clearTimeout(t);
  }, [i, manual, seen, tabs.length, interval]);
  const tab = tabs[i];
  return (
    <div className="lp-tabs" ref={ref}>
      <div className="lp-tablist" role="tablist" aria-label="Platform">
        {tabs.map((t, j) => (
          <button
            key={t.key}
            role="tab"
            type="button"
            aria-selected={j === i}
            className={`lp-tab${j === i ? " active" : ""}`}
            onClick={() => {
              setManual(true);
              setI(j);
            }}
          >
            {t.label}
            {j === i && !manual && seen ? <span className="lp-tab-progress" style={{ animationDuration: `${interval}ms` }} /> : null}
          </button>
        ))}
      </div>
      <div className="lp-tabpanel" role="tabpanel" key={tab.key}>
        <div className="lp-tabcopy">
          <h3>{tab.title}</h3>
          <p>{tab.text}</p>
          <ul className="lp-points">
            {tab.points.map((p) => (
              <li key={p}>{p}</li>
            ))}
          </ul>
        </div>
        <div className="lp-tabvisual">{tab.visual}</div>
      </div>
    </div>
  );
}

export interface Step {
  title: string;
  text: string;
  visual: ReactNode;
}

// Scroll-driven steps: the visual on the left stays in place and changes as each step passes.
export function ScrollSteps({ steps }: { steps: Step[] }) {
  const [active, setActive] = useState(0);
  const refs = useRef<(HTMLDivElement | null)[]>([]);
  useEffect(() => {
    if (typeof IntersectionObserver === "undefined") return;
    const io = new IntersectionObserver(
      (entries) => {
        for (const e of entries) if (e.isIntersecting) setActive(Number((e.target as HTMLElement).dataset.i));
      },
      { rootMargin: "-45% 0px -45% 0px" },
    );
    refs.current.forEach((el) => el && io.observe(el));
    return () => io.disconnect();
  }, []);
  return (
    <div className="lp-scrolly">
      <div className="lp-scrolly-visual" aria-hidden="true">
        <div className="lp-scrolly-frame" key={active}>
          {steps[active].visual}
        </div>
        <div className="lp-scrolly-dots">
          {steps.map((_, i) => (
            <span key={i} className={i === active ? "on" : ""} />
          ))}
        </div>
      </div>
      <div className="lp-scrolly-steps">
        {steps.map((s, i) => (
          <div key={s.title} ref={(el) => (refs.current[i] = el)} data-i={i} className={`lp-scrolly-step${i === active ? " active" : ""}`}>
            <span className="lp-step-n">{String(i + 1).padStart(2, "0")}</span>
            <h3>{s.title}</h3>
            <p>{s.text}</p>
          </div>
        ))}
      </div>
    </div>
  );
}
