import { Link } from "react-router-dom";
import { Reveal } from "../../motion";
import { useSession } from "../../session";

const MODULES = [
  {
    tag: "Module 1",
    title: "Anomaly detection",
    text: "Falls, fights and left objects are flagged on every frame, checked a second time by a specialist model, and sent at once when harm is confident.",
  },
  {
    tag: "Module 2",
    title: "Re-identification",
    text: "People keep a pseudonymous id across cameras and days from clothing and gait, never from faces. When the evidence is thin, it says so instead of guessing.",
  },
  {
    tag: "Module 3",
    title: "Person search",
    text: "Describe someone in plain words, including local clothing such as shalwar kameez or abaya, and get ranked sightings limited by time and place.",
  },
];

const STEPS = [
  { n: "1", title: "Every frame", text: "Shared perception finds people and objects once per frame and tracks them on each camera." },
  { n: "2", title: "A second look", text: "Only flagged clips get a specialist model. A confident harm alert goes out without waiting." },
  { n: "3", title: "Reasoning", text: "Uncertain cases and operator questions go to a local reasoning model that cites the evidence for every sentence." },
  { n: "4", title: "The record", text: "Each step lands in a hash-chained log, so any verdict can be replayed exactly and any tampering shows." },
];

const ROLES = [
  { title: "Operators", text: "Watch the live wall, act on alerts, read cited cases and search for people across cameras." },
  { title: "Annotators", text: "Review machine proposals with the keyboard in a focused screen, with faces blurred and every item timed." },
  { title: "Administrators", text: "Approve accounts and roles, follow the annotation study, promote models and watch the system's health." },
];

export default function HomePage() {
  const { session, home } = useSession();
  return (
    <>
      <section className="hero">
        <div className="hero-copy">
          <p className="eyebrow fade-in">Campus security, explained</p>
          <h1 className="hero-title fade-in delay-1">Every alert says what it rests on.</h1>
          <p className="hero-lead fade-in delay-2">
            Parallax watches many cameras, finds what needs attention, follows people across cameras and days without using faces, and answers
            questions with evidence you can check. It runs entirely inside the lab.
          </p>
          <div className="hero-actions fade-in delay-3">
            {session ? (
              <Link to={home()} className="btn btn-primary btn-lg">
                Open the console
              </Link>
            ) : (
              <>
                <Link to="/signin" className="btn btn-primary btn-lg">
                  Sign in
                </Link>
                <Link to="/signup" className="btn btn-lg">
                  Request access
                </Link>
              </>
            )}
          </div>
        </div>
        <div className="hero-art fade-in delay-2" aria-hidden="true">
          <svg viewBox="0 0 420 300" className="hero-svg">
            <g className="hero-frames">
              <rect x="20" y="30" width="170" height="110" rx="4" />
              <rect x="230" y="30" width="170" height="110" rx="4" />
              <rect x="20" y="170" width="170" height="110" rx="4" />
              <rect x="230" y="170" width="170" height="110" rx="4" />
            </g>
            <g className="hero-people">
              <rect className="hero-box b1" x="60" y="62" width="26" height="58" />
              <rect className="hero-box b2" x="300" y="70" width="24" height="54" />
              <rect className="hero-box b3" x="110" y="200" width="26" height="60" />
            </g>
            <path className="hero-link" d="M86 92 C 170 92, 220 96, 300 96" />
            <path className="hero-link l2" d="M312 124 C 300 190, 200 200, 136 228" />
            <g className="hero-ids">
              <text x="60" y="56">P17</text>
              <text x="300" y="64">P17</text>
              <text x="110" y="194">P17</text>
            </g>
          </svg>
        </div>
      </section>

      <section id="modules" className="site-section">
        <Reveal>
          <h2 className="section-title">Three modules, one perception layer</h2>
          <p className="section-lead">Each module writes what it finds to a shared store, keyed by the tracklet it saw. They never call each other.</p>
        </Reveal>
        <div className="card-grid">
          {MODULES.map((m, i) => (
            <Reveal key={m.title} as="article" className="feature" delay={i * 90}>
              <span className="feature-tag">{m.tag}</span>
              <h3>{m.title}</h3>
              <p>{m.text}</p>
            </Reveal>
          ))}
        </div>
      </section>

      <section id="how" className="site-section alt">
        <Reveal>
          <h2 className="section-title">How a frame becomes a verdict</h2>
          <p className="section-lead">A three tier cascade keeps cost low: most frames never reach the reasoning model.</p>
        </Reveal>
        <ol className="steps">
          {STEPS.map((s, i) => (
            <Reveal key={s.n} as="li" className="step" delay={i * 90}>
              <span className="step-n">{s.n}</span>
              <div>
                <h3>{s.title}</h3>
                <p>{s.text}</p>
              </div>
            </Reveal>
          ))}
        </ol>
      </section>

      <section id="privacy" className="site-section">
        <Reveal className="privacy">
          <h2 className="section-title">Built around privacy</h2>
          <ul className="checks">
            <li>No face recognition and no names. People are pseudonymous ids such as P17.</li>
            <li>Footage and anything derived from it never leave the lab network; the reasoning model runs locally.</li>
            <li>Faces are blurred in every view by default. Revealing one needs a reason and is logged.</li>
            <li>The original footage is read only. Every tool refuses to write near it and checks that nothing changed.</li>
            <li>The agent abstains when evidence is thin, and a confirmed harm is never downgraded.</li>
          </ul>
        </Reveal>
      </section>

      <section id="roles" className="site-section alt">
        <Reveal>
          <h2 className="section-title">Who uses it</h2>
          <p className="section-lead">What you see depends on your role. An administrator approves each account and chooses its role.</p>
        </Reveal>
        <div className="card-grid">
          {ROLES.map((r, i) => (
            <Reveal key={r.title} as="article" className="feature" delay={i * 90}>
              <h3>{r.title}</h3>
              <p>{r.text}</p>
            </Reveal>
          ))}
        </div>
        <Reveal className="cta">
          {session ? (
            <Link to={home()} className="btn btn-primary btn-lg">
              Open the console
            </Link>
          ) : (
            <Link to="/signup" className="btn btn-primary btn-lg">
              Request access
            </Link>
          )}
        </Reveal>
      </section>
    </>
  );
}
