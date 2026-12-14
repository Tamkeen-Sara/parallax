import { useEffect, useRef, useState } from "react";
import { Link, useNavigate } from "react-router-dom";
import { api } from "../../api";
import { Reveal } from "../../motion";
import { useSession } from "../../session";
import { deferred3D } from "../../three/Deferred3D";
import { AutoTabs, CountUp, Marquee, ScrollSteps, ScrollWords, magnet, type Step, type Tab } from "./widgets";

const HeroScene = deferred3D(() => import("../../three/HeroScene"));

// Where "Open the live view" leads once the camera has flown down.
const LIVE_VIEW = "/monitor/site";

// The public home page, open to everyone. Signed in, its calls to action lead back into the
// console instead of to sign in. Every number on it is real and names its dataset.

function Actions() {
  const { session, home } = useSession();
  if (session) {
    return (
      <div className="lp-actions">
        <Link to={home()} className="btn btn-primary btn-lg">
          Open the console
        </Link>
        <span className="lp-note">
          Signed in as <span className="mono">{session.pseudonym}</span>
        </span>
      </div>
    );
  }
  return (
    <div className="lp-actions">
      <Link to="/signup" className="btn btn-primary btn-lg">
        Request access
      </Link>
      <Link to="/signin" className="btn btn-lg">
        Sign in
      </Link>
    </div>
  );
}

const STACK = [
  "RF-DETR detection",
  "RTMPose keypoints",
  "ByteTrack tracking",
  "SigLIP 2 embeddings",
  "CLIP-ReID appearance",
  "Qwen3 reasoning, local",
  "Qwen3-VL eyes, local",
  "Hash-chained event log",
  "PostgreSQL with pgvector",
  "FastAPI and React",
];

function TilesArt({ highlight = -1 }: { highlight?: number }) {
  return (
    <svg viewBox="0 0 320 200" className="lp-art">
      {[0, 1, 2, 3].map((i) => (
        <g key={i} transform={`translate(${(i % 2) * 160 + 6} ${Math.floor(i / 2) * 100 + 6})`}>
          <rect width="148" height="88" rx="4" className={`lp-art-tile${i === highlight ? " hi" : ""}`} />
          <rect x={30 + i * 18} y="26" width="16" height="44" className="lp-art-box" />
        </g>
      ))}
    </svg>
  );
}

function LinkArt() {
  return (
    <svg viewBox="0 0 320 200" className="lp-art">
      <rect x="10" y="40" width="110" height="120" rx="4" className="lp-art-tile" />
      <rect x="200" y="40" width="110" height="120" rx="4" className="lp-art-tile" />
      <rect x="52" y="70" width="24" height="64" className="lp-art-box" />
      <rect x="244" y="74" width="24" height="60" className="lp-art-box" />
      <path d="M76 100 C 140 60, 180 140, 244 104" className="lp-art-link" />
      <text x="40" y="62" className="lp-art-text">P17 · day 1</text>
      <text x="228" y="62" className="lp-art-text">P17 · day 2</text>
    </svg>
  );
}

function SearchArt() {
  return (
    <svg viewBox="0 0 320 200" className="lp-art">
      <rect x="10" y="14" width="300" height="34" rx="4" className="lp-art-tile hi" />
      <text x="24" y="36" className="lp-art-text">woman in a black abaya, Corridor 3, after 2 pm</text>
      {[0, 1, 2, 3].map((i) => (
        <g key={i} transform={`translate(${10 + i * 76} 66)`}>
          <rect width="66" height="110" rx="4" className="lp-art-tile" />
          <rect x="22" y="22" width="22" height="60" className="lp-art-box" style={{ opacity: 1 - i * 0.2 }} />
          <text x="8" y="100" className="lp-art-text">{(0.91 - i * 0.07).toFixed(2)}</text>
        </g>
      ))}
    </svg>
  );
}

function CaseArt() {
  return (
    <svg viewBox="0 0 320 200" className="lp-art">
      <rect x="10" y="10" width="300" height="180" rx="4" className="lp-art-tile" />
      {[0, 1, 2].map((i) => (
        <g key={i} transform={`translate(26 ${36 + i * 40})`}>
          <rect width={200 - i * 30} height="10" rx="2" className="lp-art-line" />
          <rect x={210 - i * 30} y="-2" width="30" height="14" rx="3" className="lp-art-chip" />
        </g>
      ))}
      <rect x="26" y="150" width="140" height="18" rx="3" className="lp-art-verdict" />
    </svg>
  );
}

function ChainArt() {
  return (
    <svg viewBox="0 0 320 200" className="lp-art">
      {[0, 1, 2, 3, 4].map((i) => (
        <g key={i}>
          <rect x={10 + i * 62} y="70" width="50" height="60" rx="4" className={`lp-art-tile${i === 4 ? " hi" : ""}`} />
          <text x={18 + i * 62} y="105" className="lp-art-text">#{41 + i}</text>
          {i < 4 ? <path d={`M${60 + i * 62} 100 h12`} className="lp-art-link" /> : null}
        </g>
      ))}
    </svg>
  );
}

const TABS: Tab[] = [
  {
    key: "detect",
    label: "Detect",
    title: "Anomalies, flagged on every frame",
    text: "Falls, fights and left objects are flagged as they happen. Flagged clips get a second look from a specialist model, and a confident harm alert goes out without waiting.",
    points: ["Pose based fall classifier, trained on Le2i and checked on UR Fall", "Left objects tracked with their owner", "Unknown kinds clustered for an operator to name"],
    visual: <TilesArt highlight={1} />,
  },
  {
    key: "reid",
    label: "Re-identify",
    title: "The same person, across cameras and days",
    text: "People keep a pseudonymous id from clothing, build and gait, never from faces. Outfits change between days, so each identity keeps a few outfits, and thin evidence ends in an honest abstention.",
    points: ["CLIP-ReID appearance, rank-1 0.939 on Market-1501", "Joint assignment that rules out impossible matches", "Known, unknown or ambiguous, never a forced guess"],
    visual: <LinkArt />,
  },
  {
    key: "search",
    label: "Search",
    title: "Find someone by describing them",
    text: "Type what you remember in plain words, including local clothing such as shalwar kameez, dupatta or abaya, and get ranked sightings inside a time and place.",
    points: ["Text to person matching with a claim check", "Time and place filters first", "Every reported sighting links to its frame"],
    visual: <SearchArt />,
  },
  {
    key: "reason",
    label: "Reason",
    title: "An agent that cites its evidence",
    text: "Uncertain cases and operator questions go to a reasoning model that runs inside the lab. Every sentence must cite a verified claim, or it is removed, and the agent abstains when evidence is thin.",
    points: ["Local Qwen3 model, no cloud calls on campus data", "A confirmed harm is never downgraded", "Budgets on rounds, time and cost"],
    visual: <CaseArt />,
  },
  {
    key: "record",
    label: "Record",
    title: "Every step on the record",
    text: "Prompts, tool calls, claims and verdicts are written to a hash-chained log. Any case can be replayed exactly, and any edit to the log breaks the chain and shows.",
    points: ["Exact replay from the log, not from the model", "Tamper check on every run", "Each footage view and correction is logged"],
    visual: <ChainArt />,
  },
];

const STEPS: Step[] = [
  { title: "See every frame", text: "Shared perception finds people and objects once per frame and tracks them on each camera. Every module reads the same tracks.", visual: <TilesArt /> },
  { title: "Flag what is unusual", text: "Tier 1 flags falls, fights, left objects and unusual motion against what is normal for that camera.", visual: <TilesArt highlight={1} /> },
  { title: "Look a second time", text: "Only flagged clips get a specialist model. A confident harm alerts the desk at once; a confident normal closes quietly.", visual: <TilesArt highlight={2} /> },
  { title: "Reason about the rest", text: "What stays uncertain goes to the agent, which gathers evidence with typed tools and concludes, or abstains.", visual: <CaseArt /> },
  { title: "Keep the record", text: "Each step lands in the hash-chained log, so the desk, the supervisor and a reviewer see the same history.", visual: <ChainArt /> },
];

const ROLES = [
  {
    title: "Operators",
    text: "Run the live desk: camera wall with ids on every person, alerts by severity, cited cases, person search and the activity log.",
    lands: "Lands on Live",
  },
  {
    title: "Annotators",
    text: "Review machine proposals in a focused, keyboard-driven screen with faces blurred, and see their own progress.",
    lands: "Lands on My work",
  },
  {
    title: "Administrators",
    text: "Approve accounts and roles, follow the annotation study, promote models through the gate and watch system health.",
    lands: "Lands on Overview",
  },
];

interface HeroNumbers {
  cameras: number;
  openAlerts: number;
  identities: number;
}

/** The active site's cameras and three live numbers, read only for a signed in account that may see them. */
function useSiteNumbers(enabled: boolean): { ids: string[]; numbers: HeroNumbers | null } {
  const [ids, setIds] = useState<string[]>([]);
  const [numbers, setNumbers] = useState<HeroNumbers | null>(null);
  useEffect(() => {
    if (!enabled) return;
    let live = true;
    Promise.all([api.cameras(), api.events({ status: "open", limit: 200 }), api.identities(1000)])
      .then(([cams, open, people]) => {
        if (!live) return;
        setIds(cams.map((c) => c.camera_id));
        setNumbers({ cameras: cams.length, openAlerts: open.length, identities: people.length });
      })
      .catch(() => live && setNumbers(null));
    return () => {
      live = false;
    };
  }, [enabled]);
  return { ids, numbers };
}

const HEADLINE = "Every camera, one picture of what is happening";

// The 3D hero (docs/mvp/reference/hero3d.html). The scene loads after the page has painted, so the
// words below are readable at once and stay readable without WebGL. Its screens carry this site's
// live streams for a signed in account that may watch them; a visitor sees the model alone.
function Hero() {
  const { session, hasRole } = useSession();
  const navigate = useNavigate();
  const watcher = !!session && hasRole("operator");
  const { ids, numbers } = useSiteNumbers(watcher);
  const [live, setLive] = useState(false);
  const ready = useRef(false);
  const target = watcher ? LIVE_VIEW : `/signin?next=${encodeURIComponent(LIVE_VIEW)}`;
  const enter = () => {
    // Without the scene there is nothing to fly through, so the page opens the live view at once.
    if (!ready.current) navigate(target);
    else setLive(true);
  };
  return (
    <section className={`hero3d${live ? " live" : ""}`} aria-label="Parallax">
      <HeroScene
        cameraIds={ids}
        live={live}
        onReady={() => (ready.current = true)}
        onLiveArrived={() => navigate(target)}
        fallback={<div className="hero3d-flat" aria-hidden="true" />}
      />
      <div className="hero3d-scrim" aria-hidden="true" />
      <div className="hero3d-copy">
        <p className="lp-eyebrow">Agentic campus surveillance, built at NUST SEECS</p>
        <h1 className="lp-title hero3d-title">
          {HEADLINE.split(" ").map((w, i) => (
            <span key={i} className="hero3d-word" style={{ animationDelay: `${0.25 + i * 0.06}s` }}>
              {w}{" "}
            </span>
          ))}
        </h1>
        <p className="lp-lead">
          Parallax follows people across cameras and days, flags what needs a decision, and answers questions with evidence you can check. All of it
          runs inside the lab.
        </p>
        <div className="hero3d-cta lp-magnet" {...magnet}>
          <button type="button" className="btn btn-primary btn-lg" onClick={enter}>
            Open the live view
          </button>
          {session ? null : (
            <Link to="/signup" className="btn btn-lg">
              Request access
            </Link>
          )}
          <a href="#how" className="btn btn-lg btn-quiet">
            How it works
          </a>
        </div>
        {numbers ? (
          <dl className="hero3d-stats" aria-label={`Live numbers for this site`}>
            <div>
              <dt>cameras</dt>
              <dd>
                <CountUp to={numbers.cameras} />
              </dd>
            </div>
            <div>
              <dt>alerts open</dt>
              <dd>
                <CountUp to={numbers.openAlerts} suffix={numbers.openAlerts >= 200 ? "+" : ""} />
              </dd>
            </div>
            <div>
              <dt>identities</dt>
              <dd>
                <CountUp to={numbers.identities} suffix={numbers.identities >= 1000 ? "+" : ""} />
              </dd>
            </div>
          </dl>
        ) : null}
        <p className="lp-note hero3d-note">
          {watcher
            ? "The buildings and walkers are an illustration; the screens show this site's live camera streams."
            : "The buildings and walkers are an illustration. Signed in, the screens show your site's live camera streams."}
        </p>
      </div>
    </section>
  );
}

export default function HomePage() {
  return (
    <div className="lp">
      <Hero />

      <section className="lp-strip" aria-label="What Parallax runs on">
        <p className="lp-strip-label">Runs on open models, on the lab's own workstation</p>
        <Marquee items={STACK} />
      </section>

      <section className="lp-section" id="platform">
        <Reveal className="lp-head">
          <p className="lp-eyebrow">The platform</p>
          <h2>Three modules, one agent, one record</h2>
          <p className="lp-sub lp-manifesto">
            <ScrollWords text="Modules never call each other. Each writes what it finds about a tracklet to a shared store, and the agent reads them as tools." />
          </p>
        </Reveal>
        <Reveal>
          <AutoTabs tabs={TABS} />
        </Reveal>
      </section>

      <section className="lp-stats">
        <Reveal className="lp-stat">
          <span className="lp-stat-value">
            <CountUp to={93.9} decimals={1} suffix="%" />
          </span>
          <span className="lp-stat-label">rank-1 re-identification on Market-1501</span>
        </Reveal>
        <Reveal className="lp-stat" delay={80}>
          <span className="lp-stat-value">
            <CountUp to={3} />
          </span>
          <span className="lp-stat-label">tiers, so most frames never reach the reasoning model</span>
        </Reveal>
        <Reveal className="lp-stat" delay={160}>
          <span className="lp-stat-value">
            <CountUp to={100} suffix="%" />
          </span>
          <span className="lp-stat-label">of agent sentences tied to a verified claim, or removed</span>
        </Reveal>
        <Reveal className="lp-stat" delay={240}>
          <span className="lp-stat-value">
            <CountUp to={0} />
          </span>
          <span className="lp-stat-label">frames sent outside the lab network</span>
        </Reveal>
      </section>

      <section className="lp-section" id="how">
        <Reveal className="lp-head">
          <p className="lp-eyebrow">How it works</p>
          <h2>From a frame to a verdict</h2>
          <p className="lp-sub">Scroll through the cascade. Each tier only passes on what it could not settle.</p>
        </Reveal>
        <ScrollSteps steps={STEPS} />
      </section>

      <section className="lp-band lp-deep" id="privacy">
        <div className="lp-band-inner">
          <Reveal className="lp-head">
            <p className="lp-eyebrow">Privacy by design</p>
            <h2>Built so it cannot become the thing people fear</h2>
          </Reveal>
          <div className="lp-privacy">
            {[
              ["No names", "People are pseudonymous ids such as P17 everywhere in the platform. Face matching is one channel of re-identification, and any link to a real name stays on the lab machine."],
              ["Inside the lab", "Footage and anything derived from it never leave the lab network. The reasoning and vision models run locally."],
              ["Read only footage", "The original footage is never modified. Every tool refuses to write near it and proves nothing changed."],
              ["Abstains when unsure", "The agent says insufficient evidence instead of guessing, and a confirmed harm is never downgraded."],
            ].map(([t, d], i) => (
              <Reveal key={t} as="article" className="lp-privacy-card" delay={i * 80}>
                <h3>{t}</h3>
                <p>{d}</p>
              </Reveal>
            ))}
          </div>
        </div>
      </section>

      <section className="lp-section" id="roles">
        <Reveal className="lp-head">
          <p className="lp-eyebrow">Who uses it</p>
          <h2>One platform, a screen for each role</h2>
          <p className="lp-sub">What you see after signing in depends on your role, which an administrator assigns.</p>
        </Reveal>
        <div className="lp-roles">
          {ROLES.map((r, i) => (
            <Reveal key={r.title} as="article" className="lp-role" delay={i * 90}>
              <h3>{r.title}</h3>
              <p>{r.text}</p>
              <span className="lp-role-lands">{r.lands}</span>
            </Reveal>
          ))}
        </div>
      </section>

      <section className="lp-cta">
        <Reveal className="lp-cta-inner">
          <h2>Ready to work with Parallax?</h2>
          <p>Request an account. An administrator will approve it and choose your role.</p>
          <Actions />
        </Reveal>
      </section>
    </div>
  );
}
