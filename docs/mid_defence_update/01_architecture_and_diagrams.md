# Architecture diagrams for SRS and SDS, current state (17 December 2026)

This file holds Mermaid source for every diagram asked for: system architecture, DB ERD, user
interface map, roles, hardware and deployment, and app flow. Every diagram is built from the real
code (`parallax/core/schemas.py`, `docs/CONTRACTS.md`, `parallax/api/*.py`,
`frontend/src/pages/`) and from `configs/sites/*.yaml`, not from the proposal's plan. Paste the
Mermaid blocks into the SRS or SDS Word document as images (render them in a Mermaid live editor
or VS Code's Mermaid preview, then insert as a picture), since Word does not render Mermaid
natively.

Where a diagram would belong: architecture overview in SDS 3 and SRS 2.1; the ERD in SDS 9; the
UI map in SRS 3.1 and SDS 10.2; roles in SRS 2.3 and SDS 11.3; hardware in SRS 3.2 and SDS 11.1;
app flow in SDS 4 and SRS 4.

---

## 1. System architecture: four pipelines, one spine

This replaces any proposal-stage diagram that showed a single monolithic pipeline. The real
system is four pipelines that never call each other directly; they share one spine
(`parallax/core`) of record types, a store, a hash-chained log, and a bundle registry.

```mermaid
flowchart TB
    subgraph SPINE["Shared spine (parallax/core)"]
        SCHEMAS["schemas.py\nrecord types"]
        STORE["store.py\nStore: put/get/query, vectors"]
        LOG["eventlog.py\nhash-chained log"]
        BUNDLE["bundle.py\nmodel bundle contract + registry"]
        CTX["context.py\nContext: settings, store, log, bus"]
    end

    subgraph P1["P1: data pipeline (parallax/pipelines/data)"]
        INGEST["Footage index\nread-only, per-camera clock offsets"]
        ANNOT["Annotation engine\nEvent Records, proposers, judges, review queue"]
        RELEASE["Dataset release\nmanifest + hash + datasheet"]
    end

    subgraph P2["P2: training pipeline (parallax/pipelines/training, notebooks/kaggle)"]
        TRAIN["Kaggle notebooks\npublic data, campus batch jobs (private, deleted after use)"]
        EXPORT["export_bundle()\nmanifest, weights, eval.json, calibration.json"]
        PROMOTE["parallax bundle import --promote\ngate suites, licence check"]
    end

    subgraph P3["P3: live pipeline (parallax/live, parallax/perception, parallax/modules)"]
        PERC["Shared perception\nRF-DETR + RTMPose + ByteTrack + SigLIP 2, once per frame"]
        M1["Module 1\nanomaly: fall, open-set discovery"]
        M2["Module 2\nre-id: appearance + gait + face, calibration, abstention"]
        M3["Module 3\nperson search: text + photo + attributes"]
        CASCADE["Three-tier cascade\nTier 1 every frame, Tier 2 specialist, Tier 3 agent"]
        AGENT["Agentic orchestrator\nevidence board, guardrails, replay"]
        ALERTS["Alert engine\n5 rule kinds, lifecycle, Firebase push"]
        ACTLOG["Activity log\nper camera window, per person"]
    end

    subgraph P4["P4: evaluation pipeline (parallax/pipelines/evaluation, configs/suites)"]
        SUITES["11 YAML suites\none pass mark per metric, gate or not"]
        RUNNER["Suite runner\nruns/eval/<run_id>/ report"]
        PUSH["Pushgateway publisher\nparallax eval run --pushgateway"]
        GRAFANA["Prometheus + Grafana\nModel quality dashboard, /metrics"]
    end

    WEBAPP["Web app and API\nparallax/api/app.py, frontend/ (React, TS, Vite)"]

    INGEST --> ANNOT --> RELEASE
    RELEASE -->|gated training data| TRAIN
    TRAIN --> EXPORT --> PROMOTE
    PROMOTE -->|production bundle version| M1
    PROMOTE --> M2
    PROMOTE --> M3

    PERC --> M1
    PERC --> M2
    PERC --> M3
    M1 --> CASCADE
    M2 --> CASCADE
    M3 --> CASCADE
    CASCADE -->|uncertain cases, operator questions| AGENT
    CASCADE --> ALERTS
    M1 --> ACTLOG
    M2 --> ACTLOG
    AGENT --> ALERTS

    PROMOTE -->|bundle version under test| SUITES
    RUNNER --> PUSH --> GRAFANA

    STORE <--> P1
    STORE <--> P3
    STORE <--> P4
    LOG <--> P3
    LOG <--> P4
    BUNDLE <--> P2
    BUNDLE <--> P3
    BUNDLE <--> P4

    P3 --> WEBAPP
    P4 --> WEBAPP
    P1 --> WEBAPP
```

Talking point for the architecture slide: at proposal time this was drawn as one pipeline with
modules bolted on. The real system separates data preparation, training, the live decision loop
and evaluation into four pipelines that only ever meet through the shared spine, which is what
lets Kaggle do all public and approved campus training work without ever touching the live
platform's code, and lets a new model enter production by registering a bundle, with no other
code change (`docs/CONTRACTS.md` section 2).

---

## 2. Live pipeline and the three-tier cascade (app flow)

This is the sequence a single sampled frame follows from camera to operator, including where the
agent and alerts sit. It replaces a proposal-stage flow that did not yet have Tier 2 specialists,
the evidence board, or the alert engine as a separate component from the modules.

```mermaid
sequenceDiagram
    participant Cam as Camera (recorded file or RTSP)
    participant Perc as Shared perception
    participant M1 as Module 1 (anomaly)
    participant M2 as Module 2 (re-id)
    participant M3 as Module 3 (search index)
    participant T1 as Tier 1 (every frame)
    participant T2 as Tier 2 (specialist, flagged clips only)
    participant Agent as Tier 3 (reasoning agent + evidence board)
    participant Alerts as Alert engine
    participant Web as Web app / operator
    participant Log as Hash-chained event log

    Cam->>Perc: sampled frame
    Perc->>Log: write perception record
    Perc->>M1: detections, pose, tracks
    Perc->>M2: detections, pose, tracks, embeddings
    Perc->>M3: detections, attributes, embeddings
    M1->>T1: event candidate (score, kind)
    T1->>Log: write event (status flagged)
    alt Tier 1 confident, no second look needed
        T1->>Alerts: signal (anomaly, outcome)
    else flagged clip needs a second look
        T1->>T2: clip (event window)
        T2->>Log: write event (status confirmed / closed_normal)
        alt confident harm
            T2->>Alerts: signal (anomaly, confirmed)
        else confident normal
            T2->>Web: closed, no alert
        else still uncertain
            T2->>Agent: escalate (status escalated)
        end
    end
    M2->>Log: identity verdict (known / unknown / ambiguous)
    M2->>Alerts: signal (identity, verdict)
    Web->>Agent: operator question (POST /api/ask)
    Agent->>Log: read verified claims only
    Agent->>Agent: evidence board check, guardrails (budget, no downgrade, cite evidence, no outside host)
    Agent->>Log: write case (verdict, claims, explanation)
    Agent-->>Web: case with cited evidence
    Alerts->>Web: alert (web) / Firebase (push, content-free on campus)
    Web->>Log: GET /api/cases/{id}/replay (re-derive verdict from the log alone)
```

Talking point: a confirmed harmful event never waits for the agent (it alerts at Tier 2), and the
agent only ever runs on cases that are genuinely uncertain or on a direct operator question. Every
sentence the agent writes cites a claim id, and every verdict can be replayed from the log alone,
without re-running any model, which is what "replay" means on the claims slide (RQ3).

---

## 3. Database ERD

Built from the document kinds and vector collections `docs/CONTRACTS.md` section 1 lists, and the
fields in `parallax/core/schemas.py`. PostgreSQL with pgvector in production, SQLite in
development; both run the same schema through the Alembic revisions in
`parallax/core/migrations`. Every row carries `site_id`, so several sites share one database
without seeing each other's data; accounts are the one exception, stored under site id `*`.

```mermaid
erDiagram
    SITE ||--o{ CAMERA : has
    SITE ||--o{ TRACKLET : scopes
    SITE ||--o{ EVENT : scopes
    SITE ||--o{ CASE : scopes
    SITE ||--o{ IDENTITY : scopes
    SITE ||--o{ ALERT : scopes

    CAMERA ||--o{ TRACKLET : observed_on
    TRACKLET }o--|| IDENTITY : "verdict: known/unknown/ambiguous"
    TRACKLET ||--o{ TRACK_BOXES : "per-frame boxes (eval only)"
    TRACKLET ||--o{ ATTIRE_TAG : "clothing attributes (search slice)"
    TRACKLET ||--o{ ACTIVITY_ENTRY : logged_in

    EVENT ||--o{ TRACKLET : names
    EVENT ||--o| CASE : escalates_to
    CASE ||--o{ CLAIM : "cites (embedded, evidence_refs)"
    CASE ||--o| CORRECTION : "operator correction"
    CASE }o--|| EVENTLOG : replays_from

    IDENTITY ||--o{ WATCHLIST_ENTRY : optional
    ALERT }o--|| ALERT_RULE : raised_by
    ALERT ||--o{ NOTIFY_PREF : filtered_by

    TRAINING_RUN ||--o{ BUNDLE : produces
    BUNDLE ||--o{ EVAL_RUN : gated_by
    DATASET_RELEASE ||--o{ TRAINING_RUN : feeds
    DATASET_RELEASE ||--o{ BUNDLE : "training.datasets links"

    USER ||--o{ SESSION : "site_id = '*'"
    USER ||--o{ CORRECTION : makes
    USER ||--o{ WATCHLIST_ENTRY : adds

    SITE {
        string site_id PK
        string data_class "campus or public"
    }
    CAMERA {
        string camera_id PK
        string site
        string location
        float clock_offset_s
    }
    TRACKLET {
        string tracklet_id PK "camera_id:local_track_id:start_frame"
        string camera_id FK
        string global_id FK "nullable, Module 2 verdict"
        float start_ts
        float end_ts
        string thumb_ref
        dict attributes "search slice, never an alert rule"
    }
    IDENTITY {
        string global_id PK "pseudonymous, e.g. P17"
        bool provisional
        int sightings
    }
    EVENT {
        string event_id PK "hash of camera, kind, time, position"
        string kind
        int tier
        string status "flagged/confirmed/closed_normal/escalated/resolved/insufficient"
        list tracklet_ids
    }
    CASE {
        string case_id PK "hash of event_id"
        string origin "event or question"
        string verdict "normal/abnormal/insufficient/answer"
        list claims
        string log_head "hash of last log record, for replay"
    }
    CLAIM {
        string claim_id PK
        string text
        string source
        float confidence
        string status "candidate/verified/rejected/unclear"
        dict detail "structured data behind the text"
    }
    ALERT {
        string alert_id PK "hash of rule, camera, subject, footage time"
        string kind "anomaly/identity/movement/analytics/health"
        string state "raised/acknowledged/resolved/false_alarm"
    }
    WATCHLIST_ENTRY {
        string global_id PK
        string reason "never attire"
        float expires_at
    }
    BUNDLE {
        string module
        string component
        string version PK
        string licence_tag "product or research"
    }
    USER {
        string pseudonym PK
        dict roles "site_id to role list"
    }
```

Note for the SDS text: `gallery_state` (Module 2's working state) and `companion_edge` exist as
document kinds but are internal to Module 2 and never served by the API, so they are left off the
ERD proper and only named in prose. `analysis_report` (the attire evaluation slice) and
`track_boxes` are evaluation-side only and never read by decision code, which is the same rule
that keeps attire out of every alert condition (`check_no_attire` in `docs/CONTRACTS.md`).

---

## 4. Roles and access

```mermaid
flowchart LR
    V["viewer\nread every screen, text search only"]
    O["operator\n+ live wall actions, photo search,\nacknowledge, ask the agent"]
    AN["annotator\n+ review screen"]
    AD["adjudicator\n+ adjudication screen"]
    SA["site_admin\neverything on one site\nexcept accounts"]
    AD2["admin\neverything on every site\n+ accounts (/api/users)"]

    V --> O
    O --> SA
    AN --> SA
    AD --> SA
    SA --> AD2

    style AD2 fill:#f8d7da
    style SA fill:#fff3cd
```

Each account's `roles` is a map from site id to a role list (or `*` for every site), so the same
pseudonym can be `operator` on `meva_a` and `viewer` on `chirla`. An account with no role on a
site gets 403 from every route of that site, so an operator on one site cannot see another
(`docs/CONTRACTS.md`, Sites and roles).

---

## 5. Hardware, deployment and the trust boundary

```mermaid
flowchart TB
    subgraph CAMPUS["Campus (SEECS), network isolated"]
        CCTV["8 campus cameras\nF: drive, read only, no backup"]
    end

    subgraph LAB["Lab network (MachVis), no restart allowed on the workstation"]
        GPU["Lab GPU workstation\nPostgreSQL + pgvector, Prometheus, Grafana,\nQwen3 (agent) and Qwen3-VL-2B (vision) servers,\nparallax serve"]
        TUNNEL["Tailscale / SSH tunnel\nfor access from a laptop off campus"]
    end

    subgraph KAGGLE["Kaggle (public cloud GPU, free tier)"]
        PUBTRAIN["Public-data training\nMarket-1501, Celeb-reID, MEVID, Avenue, Le2i, RSTPReid, PA-100K"]
        CAMPUSBATCH["Campus batch jobs\nperception cache, V-JEPA features, training,\nprivate dataset, deleted after use\n(approved 14-15 Dec 2026)"]
    end

    subgraph EXT["Outside the lab network"]
        HF["Hugging Face\npublic data only"]
        HOSTED["Hosted APIs (Anthropic, Groq)\npublic sites only, off by default,\nrefused on any campus site"]
    end

    LAPTOP["Student laptop\nCPU fallback run, dev, demo client"]

    CCTV -. "read only, copy never move" .-> GPU
    CCTV -. "copy into a private Kaggle dataset,\ndeleted after use" .-> CAMPUSBATCH
    GPU -->|bundle export| CAMPUSBATCH
    CAMPUSBATCH -->|bundle import| GPU
    PUBTRAIN -->|bundle import| GPU
    GPU <-->|annotated public data only| HF
    LAPTOP <-->|tunnel| TUNNEL
    TUNNEL --- GPU
    GPU -.->|refused on data_class: campus\ncheck_egress| HOSTED

    classDef refused stroke:#dc3545,stroke-dasharray: 5 5
    class HOSTED refused
```

Talking point for hardware procurement: the only GPU hardware this project needed to buy is none,
by design. The lab already owns the GPU workstation; Kaggle's free tier covers every public
training run and, since 14-15 December, approved campus batch jobs in a private, deleted-after-use
dataset; the live platform and the agent itself still never leave the lab network on a campus
site. If procurement is asked about directly: the one open item is whether the lab workstation's
GPU memory is enough for Qwen3-8B plus Qwen3-VL-2B plus the live pipeline running at once, which
is why the agent suite (`configs/agent_suite/`) is still queued for a dedicated run rather than
run alongside the six-camera perception job.

---

## 6. User interface map

Built from `frontend/src/pages/` (22 shared pages, 12 admin-only pages, plus the label workflow
pages already covered by role in section 4). One `data_class` applies per site, so the same
screens serve a public demo site and the real campus site; only the data behind them, and the
alert content, changes.

```mermaid
flowchart TD
    LOGIN["Sign in\n(pseudonym + password, roles per site)"]

    subgraph OPS["Operational screens (viewer and up)"]
        LIVEWALL["Live Wall\nall cameras, boxes, ids"]
        CAMPAGE["Camera (full screen)\nsharp boxes, hover attributes"]
        EVENTS["Events"]
        CASES["Cases"]
        PEOPLE["People / Identity"]
        ACTIVITY["Activity log"]
        CLASSES["Classes (timetable-aware)"]
        ANALYTICS["Analytics (occupancy, flows)"]
        SITEVIEW["3D site view"]
        ALERTSPG["Alerts"]
        WATCHLIST["Watchlist"]
        ASK["Ask the agent"]
        SEARCH["Search (text)"]
        PHOTOSEARCH["Photo search"]
        REPLAY["Replay a case"]
        PROFILE["Profile / Notifications"]
    end

    subgraph LABELWF["Label workflow (annotator / adjudicator)"]
        REVIEW["Review queue"]
        ADJUD["Adjudicate"]
        LQ["Label quality"]
        LREL["Label releases"]
        WORK["Work (task picker)"]
    end

    subgraph ADMIN["Admin (site_admin / admin only)"]
        OVERVIEW["Overview"]
        USERS["Users and roles"]
        SITES["Sites"]
        DATA["Data pipeline"]
        PIPELINE["Pipeline tools"]
        ANNOT["Annotation"]
        TRAINING["Training / model registry"]
        REGISTRY["Bundle registry"]
        EVAL["Evaluation"]
        SYSTEM["System (throughput, latency, tiers, cost)"]
        CONCEAL["Concealing attire (evaluation slice)"]
        AUDIT["Audit log"]
        ALERTRULES["Alert rules editor"]
    end

    LOGIN --> OPS
    LOGIN --> LABELWF
    LOGIN --> ADMIN
    LIVEWALL --> CAMPAGE
    EVENTS --> CASES
    CASES --> REPLAY
    PEOPLE --> ACTIVITY
    ASK --> CASES
```

Talking point: the attire screen (`Concealing.tsx`) is deliberately under Admin, as an evaluation
slice, not an operator-facing search filter or alert condition, which is the direct, visible
evidence for the "attire is never an alert rule" claim when a committee member asks to see it.
