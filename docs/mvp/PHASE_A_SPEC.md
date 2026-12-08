# Phase A: the complete platform on public data, build spec for Claude Code

Version 1, 6 December 2026. Window: Monday 7 December to Sunday 20 December 2026 (14 days).
Owner of every task until reassigned: Tamkeen. Read `CLAUDE.md` first, then this file.

Phase A ends when the whole platform runs end to end on two public sites with measured results, so
that Phase B (campus data) only swaps the data, fine tunes on the campus ground truth and repeats the
evaluation. Nothing in this file is optional and nothing may be dropped to save time. If a task is
impossible as written, stop, write the reason in `docs/mvp/BLOCKERS.md` and continue with the next
task that does not depend on it.

## Hard rules for Phase A

1. Public data only. No campus footage, frame or label is used in Phase A. The campus footage rules
   in `CLAUDE.md` still apply to anything that touches it.
2. Compute: Kaggle GPUs for every training, perception and evaluation run, driven from VS Code with
   the Kaggle CLI through `parallax/pipelines/training/kaggle.py` (push, wait, download) and the code
   dataset it publishes. Storage: the laptops only. Large data lives in private Kaggle Datasets and is
   mounted by notebooks; it is never downloaded whole to a laptop. The laptop runs the platform from
   perception caches and bundles produced on Kaggle.
3. Every model enters as a bundle (`manifest.json`, weights, `eval.json`, `calibration.json`) with a
   licence tag. Every dataset has its licence recorded in `docs/LICENCES.md`.
4. No number is reported unless a run produced it. Each result goes to `results/<name>.json` with the
   run id, commit, bundle versions and dataset version. Simulated or scripted output is labelled as such.
5. Same footage plus same bundles plus same config gives the same identities and events. Any change
   that breaks this is a bug.
6. One commit per task, with its tests. CPU tests must pass without network (`python -m pytest -q`).
7. Text style everywhere (code, comments, UI, docs, commits): no em dashes, no en dashes, no emojis,
   complete sentences.

## The two public sites

- Site A, `configs/sites/meva_a.yaml`, `data_class: public`, `site_id: meva_a`. A subset of MEVA KF1
  with MEVID identities (licence CC BY 4.0 for both; cite Corona et al., WACV 2021 and Davila et al.,
  WACV 2023). It runs every module, analytic, alert kind and the trajectory replay.
- Site B, `configs/sites/chirla.yaml` with `site_id: chirla_b`. The existing CHIRLA site (CC BY 4.0).
  It proves that the platform holds two sites at once.
- Component benchmarks that no site covers stay as evaluation suites: Market-1501, Celeb-reID,
  RSTPReid, GREW, Avenue, Le2i, a pedestrian attribute benchmark and a face verification benchmark.

## Day plan

| Days | Tasks |
| --- | --- |
| 1 | F1 to F4, D1 started on Kaggle, U1 started |
| 2 | F5, F6, D1 finished, C tasks pushed to Kaggle in parallel |
| 3 | D2, U1 finished and approved, C tasks continue |
| 4 to 5 | M1 to M4, P1 started, U2 started |
| 6 to 8 | P1 to P4, M tasks finished, U2 continues |
| 9 to 11 | P tasks finished, U2 and U3, A1 started |
| 12 to 13 | U3 finished, A1, every result table |
| 14 | A2 acceptance and demo |

Kaggle quota is the hard limit. Push C and D runs on day 2 so they finish while the platform work
continues, and use the team's three Kaggle accounts if one runs out.

## F. Foundations

### F1. Persistent identities
- Problem: `parallax serve` resets the store on every start (`reset` defaults to true) and the Re-ID
  gallery is built empty in memory (`Gallery.next_no = 1`), so ids change after every restart.
- Save the gallery (identities, prototypes, sightings, provisional flags, `next_no`, camera means,
  companion graph) to the store after every assignment batch and restore it in `ReIDModule.load`.
- `serve` defaults to `--no-reset`. Add `parallax reset --site <site>` that asks for confirmation.
- Acceptance: run 3 minutes, stop, start again, run 3 more minutes: no id from the first run is reused
  for a different person and returning people keep their ids (test with the synthetic demo).

### F2. Deterministic replay
- Add `live.mode: realtime | replay`. In replay every sampled frame is processed in order and nothing
  is skipped when processing is slower than real time; worker threads hand results back in frame
  order. Random seeds are fixed per run.
- The frontend player shows the frame the server is processing (time from the server), never an
  independent copy that restarts on reload.
- Acceptance: two replay runs of the same site produce identical ids and an identical event digest
  (hash of events sorted by time); a test checks this on the demo site.

### F3. Site id everywhere
- Every stored document (cameras, tracklets, identities, events, cases, alerts, activity, analytics,
  annotation items) carries `site_id`. The server can load several site files at once; the API takes
  `site` on every list and search route; ids are unique per site.
- Accounts get roles per site (`{"meva_a": ["operator"], "*": ["admin"]}`); add the roles `site_admin`
  and `viewer`. Migrate existing documents to the site they came from.
- Acceptance: sites A and B served together; an operator of A sees nothing of B; tests for the role check.

### F4. PostgreSQL with pgvector
- `docker-compose.yml` service for PostgreSQL 16 with pgvector; `Store` uses it when the url is
  `postgresql://`; `VectorTable.search` uses pgvector there; SQLite stays for tests and quick runs.
  Alembic migrations from the current schema.
- Acceptance: the full test suite passes on SQLite and, with a marker, on PostgreSQL in Docker.

### F5. Kaggle runner for any notebook
- `parallax kaggle run <notebook> --datasets a,b --gpu --out runs/kaggle/<name>`: publish the code
  dataset from the current commit, push, wait, download, and write the run record (commit, datasets,
  duration, status). Reuse `parallax/pipelines/training/kaggle.py`.
- `parallax kaggle dataset create|version <folder> --slug <slug> --private` for derived datasets.
- Acceptance: a smoke notebook runs on a GPU and its output arrives under `runs/kaggle/`.

### F6. Licence register and site config skeletons
- Add MEVA, MEVID, every benchmark dataset and every new model (face, attribute, anomaly) to
  `docs/LICENCES.md` with tags. Write `meva_a.yaml` with placeholders filled by D1.

## D. Data

### D1. MEVA site A on Kaggle
- A Kaggle notebook with internet on downloads the MEVA metadata package (site map, camera list,
  KRTD camera models, coarse 3D site model PLY), the MEVID annotations from github.com/Kitware/mevid,
  the evaluation level activity annotations, and the actor GPS logs.
- `scripts/meva/select_subset.py` picks 8 to 12 cameras over one or two days where MEVID identities
  and evaluation level activity labels overlap, with indoor and outdoor views, at least one pair of
  overlapping views and one chain of non overlapping views. It prints the size before download.
- The notebook downloads only that subset from the MEVA public S3 bucket and publishes it as the
  private Kaggle Dataset `parallax-meva-site-a` with a manifest (files, sizes, licence, selection seed).
- Converters write, into the repo (small files only): camera list and links, camera models, the site
  map, the coarse 3D model for the frontend, activity labels, MEVID identities, and GPS truth in the
  formats the platform reads (`docs/CONTRACTS.md`).
- Acceptance: the dataset exists on Kaggle, the manifest lists the licence, and `meva_a.yaml` loads.

### D2. Perception caches
- Build perception caches for site A and site B on Kaggle with `scripts/kaggle_perception_cache.py`
  (RF-DETR, RTMPose, ByteTrack, SigLIP 2, appearance, face). Download only the caches to the laptop.
- Acceptance: `parallax serve --site configs/sites/meva_a.yaml` replays site A on the laptop from the cache.

## C. Component reproduction (one Kaggle notebook each, run in parallel)

Each produces a bundle or an evaluation record and a row in `results/components.json` with the paper's
number beside ours. Finish line: the paper's number on the paper's protocol. Time box: one run plus one
fix. If the number is not reached, record the gap and the reason, keep the best version and move on.

| Task | Component | Benchmark and protocol | Paper number to reach |
| --- | --- | --- | --- |
| C1 | CLIP-ReID ViT-B/16 with both training stages (the prompt learning stage is likely missing now) | Market-1501 | Rank-1 95.4, mAP 90.5 |
| C2 | Clothing change appearance model | Celeb-reID and MEVID | MEVID paper baselines; Celeb-reID above 51.2 Rank-1 |
| C3 | Long term Re-ID | CHIRLA official four scenario protocol | CHIRLA paper baselines |
| C4 | Face detection and face embedding (open licence model, record the tag) | A standard face verification benchmark | The model's published number |
| C5 | SkeletonGait | GREW, with GREW keypoints and with RTMPose keypoints | The paper's SkeletonGait number; report the keypoint gap |
| C6 | Text person search (IRRA recipe on CLIP ViT-B/16) | RSTPReid | Rank-1 60.2 |
| C7 | Video anomaly model | Avenue, micro frame AUC | The chosen paper's number |
| C8 | Fall model | Le2i on one published protocol, plus our held out rooms | The chosen paper's number |
| C9 | Pedestrian attribute model with head covering, face covering and outer layer heads | A public pedestrian attribute benchmark | The chosen paper's number |
| C10 | Local reasoning model (Qwen3 through vLLM on Kaggle) | `configs/suites/orchestrator_soundness.yaml` | Soundness and replay within 5 points of the hosted model run |

## M. Modules (our pipelines, evaluated on task shaped protocols)

Each module task ends with a table in `results/` that adds one change per row against a simple
baseline pipeline, measured on site A unless stated.

- M1. Re-ID: add the face channel to scoring and routing (face when visible and reliable, appearance,
  gait), keep abstention and joint assignment. Measure MTMC IDF1, wrong id rate, cross day
  consistency and clothing change consistency on MEVID cameras of site A, and the CHIRLA table on site B.
- M2. Anomaly: Tier 1 and Tier 2 with the C7 and C8 bundles plus MEVA activity events (for example
  abandoning a package). Measure event precision and recall on MEVA evaluation level labels and
  confirmed alerts per camera hour.
- M3. Search: text search (C6), photo search and attribute filters (C9) including attire as a search
  attribute. Measure Rank-1 and mAP on RSTPReid and attribute retrieval on site A.
- M4. Agent: the local model (C10) is the default; measure evidential soundness, abstention effect and
  exact replay on site A cases.

## P. Platform features

### P1. Alert engine
- One engine reads events from every module and evaluates per site rules. Five kinds: anomaly,
  identity (watchlist match by face or appearance), movement (zone entry, loitering, wrong way,
  after hours), analytics threshold, system health (camera offline, frozen, dropped frames).
- Rules are documents an admin edits per site (kind, condition, severity, cooldown, recipients).
  Attire may never appear in a rule condition; a test enforces this.
- Lifecycle: raised, acknowledged, resolved or false alarm, each step logged with who and when. A false
  alarm stores the evidence as feedback for the module that raised it.
- Delivery: the web app (live alert centre and toasts) and phone notifications through Firebase Cloud
  Messaging web push, with recipients per site and per severity.
- Acceptance: each kind fires from a scripted event on site A, reaches the web app and a test phone,
  and every lifecycle step is in the event log.

### P2. Analytics
- Public set, computed on site A and checked against MEVA labels where they exist: occupancy per
  camera over time and peak hours, flows between cameras, dwell time per zone, activity counts,
  unknown person rate, camera health.
- Campus set, implemented now against the label names in `docs/gt/ANNOTATOR_GUIDE.md` and tested with
  synthetic data, so Phase B only connects campus data: attendance against the timetable, late
  arrivals and early exits, phones out and heads down over a class, per person activity mix, teacher
  activity over a class, room state over the day, laptop and bag share, corridor flows, unusual events
  per camera and week, recognition quality by attire, camera health. No emotion or attention inference.
- API routes per site and time range; each analytic states its source and its ground truth.

### P3. Trajectories and replay
- Project tracks to the ground plane with the KRTD camera models; learn camera to camera transition
  times from site A tracks; use them as a feasibility prior in M1.
- Trajectory replay API: one identity's path over time across cameras with clips per segment.
- Measure path error against the GPS truth and transition time error.
- Campus: read the camera links in `configs/sites/campus_camera_links.yaml` (no footage in Phase A).

### P4. Annotation pipeline, every label type, end to end
- Proposer and judge for every label type: person boxes and tracks, visibility, posture, activity,
  teacher activity, clothing attributes and coverings, objects, ignore regions, scene, notable events,
  descriptions and identity pairs. Measure each against public truth (MEVA, MEVID, RSTPReid, the
  attribute benchmark) in `results/annotation_engine.json`.
- One full loop on site A: proposals, review in our review screen by a person on a small sample, a
  release, retraining one model on it, and the measured gain. Simulated reviews are marked as such.
- The comparison with the manual campus ground truth waits for Phase B.

## U. Frontend revamp (nothing removed, everything reorganised)

### U1. Information architecture and design (days 1 to 3)
- Group every existing page into five areas with a landing page each that explains what is inside:
  Monitor (live wall, alert centre, site 3D view), Investigate (cases, events, people and identity,
  search, photo search, ask, trajectory replay), Insights (analytics, activity, attire analysis),
  Label (review, adjudicate, annotation), Admin (sites, users and roles, alert rules, models and
  registry, evaluation, training, pipeline, system). Write the map of old page to new place in
  `docs/mvp/IA.md`; no existing page or function may be missing from it.
- A design system (tokens, type, components) and mockups for each area, approved by Tamkeen before U2.

### U2. Build (days 4 to 13)
- New shell with the five areas and a site switcher, then each area. A 3D site view built with
  react-three-fiber from the MEVA 3D model and camera models, showing cameras, live tracks and alerts;
  the trajectory replay plays on it. Analytics dashboards and the alert centre are new screens.
- Performance budget: first load under 2 seconds on the lab network, route level code splitting,
  virtualised long lists, 3D loaded only on the pages that use it, no layout shift.
- Accessibility: keyboard navigation, contrast checks (`scripts/check_contrast.py`).

### U2a. Motion and 3D reference
- The working prototypes in `docs/mvp/reference/` (three.js r128, open them in a browser) are the
  reference for motion and 3D. Rebuild their behaviour in react-three-fiber with drei and postprocessing,
  in all three themes, loaded only on the routes that use it. Sage is the default theme everywhere
  (deep sage ground, cream buildings, burgundy accents); Midnight and Ink stay one click away.
  - `hero3d.html`: the landing hero (generic site, illustrated feeds).
  - `seecs3d.html`: the SEECS ground floor from the team's floor plan (CR1 to CR6, the corridors,
    Entrances 1 and 2, cameras F08, F10, F09, F01, F03, F05). This is the campus site view for Phase B.
  - `hero3d_real.html` and `seecs3d_real.html`: the same scenes with real SEECS CCTV loops on the
    floating screens and in the camera panel, and each camera's empty room plate in its view. Their media
    is campus footage and is never committed: run `python scripts/viz/clip_media.py` to make it in
    `runs/viz/media`. In the platform the feeds come from the live stream endpoints, not these files.
  - The design canvas "Parallax redesign: five areas" (link in `docs/mvp/IA.md`) is the layout
    reference for every area; its real footage copy shows the camera tiles, evidence and crops with
    real frames.
- When the phone scans of SEECS arrive (`runs/viz/scans/`, Gaussian splats or textured meshes), the
  campus site view loads them in place of the floor plan boxes, placed on the floor plan.
- Landing hero (`/`): the opening fly-in over the site, the slow orbit, people walking their tracks with
  ids, camera view cones sweeping, the pulsing alert, the floating glass screens in an arc showing live
  feeds, bloom and soft fog in Midnight and Ink and a calm version in Sage, the headline words rising in
  turn and the counters counting up. "Open the live view" glides the camera down and slides the panels in.
- Monitor, Site in 3D (`/monitor/site`) and the trajectory replay use the same scene, built from the MEVA
  site model and the KRTD camera models (P3) instead of boxes: real buildings, real camera positions and
  view cones, people placed from their ground plane tracks. Clicking a camera flies to it and opens its
  feed; the timeline scrubs every track; an identity's replay draws its path across cameras.
- Motion on the other screens (design decisions in `docs/mvp/IA.md`): page and panel transitions, numbers
  that count, charts that draw in, cards that enter and settle, skeleton loading. 150 to 300 ms, never
  blocking input.
- prefers-reduced-motion stops every animation and the auto orbit; the scene stays usable. Without WebGL
  the pages fall back to a still image of the scene and the same panels.
- Performance: the 3D bundle loads after first paint; 50 frames per second on the lab workstation and a
  mid range laptop, measured and written to `results/frontend_perf.json`.

### U3. Self explaining pages
- Every page states in one line what it is for and what the user can do there; empty states explain
  what will appear. Admin pages replace the current tab maze with the Admin area structure.

## S. No stand-ins and no empty values (applies to every page and every task)

A page that renders is not a page that works. Every value the platform shows must come from a real
producer on sites A and B. The frontend audit of 7 December 2026 found raw "None", "Not gated" and "No
pinned version" cells in Evaluation, raw JSON on the event page, empty Training and Registry pages, and
the stand-in banner on every page. These are functional gaps, not styling.

### S1. Remove the stand-ins on real sites
- Every stand-in listed in `CLAUDE.md` ("What is real and what is a stand-in") is replaced on sites A
  and B by its real component: RF-DETR and RTMPose instead of sidecar or motion detection, the CLIP-ReID
  appearance bundle instead of the histogram embedder, the SkeletonGait bundle instead of the heuristic
  gait, the fall bundle instead of the persistence rule, the search bundle instead of colour attributes,
  the local reasoning model instead of the scripted planner, PostgreSQL instead of SQLite.
- Add `allow_standins: false` as the default for every site with `data_class: public` or `campus`. A
  site that would load a stand-in refuses to start and names the missing bundle. Stand-ins stay only for
  the synthetic demo and the CPU test suite.
- Acceptance: the stand-in banner is empty on sites A and B.

### S2. Every displayed value has a real producer
- Write `docs/mvp/FIELD_MAP.md`: for every page, every field it shows, the API route that serves it and
  the code that produces it. Mark each producer real, stand-in, missing or obsolete.
- Fix every stand-in and missing producer. Nothing is removed from the platform; an obsolete field moves
  to where it belongs or is replaced by the value it was meant to show.
- Known items: Evaluation metrics without pass marks, "Change vs pinned" with no pinned version (pin the
  production version of every bundle after the C tasks), Training and Registry reading an empty registry
  on the laptop (read the real registry and the Kaggle run records), the event page showing raw payload
  JSON (render it as fields with meaning).

### S3. No raw placeholders in the interface
- The interface never shows "None", "null", "undefined", "NaN", "n/a" or an empty table without words.
  A value that is legitimately absent shows one sentence that says why and when it will appear.
- Evaluation groups metrics into gated metrics (each with its pass mark and the reason for it) and
  monitors (no ground truth, so no threshold, stated once for the group). Each run starts with a summary:
  what passed, what failed, and what changed since the pinned version.
- S3 never hides a missing producer: fix S2 first, then the wording.

### S4. Automated page audit
- `scripts/ui_audit.py` (Playwright) signs in once per role on site A and on site B, opens every route
  including detail pages reached from real ids, and fails on: placeholder text from S3, the stand-in
  banner, console errors, API calls that return 4xx or 5xx, and empty tables or charts where the site has
  data. It saves a screenshot of every page under `runs/ui_audit/<site>/`.
- It runs at the end of every U and P task and in CI against a recorded site A store.
- Acceptance: the audit passes on sites A and B with zero findings.

## A. Acceptance

- A0. The S4 page audit passes on both sites with zero findings.
- A1. One command each: `parallax eval run --site meva_a --all` and the same for `chirla_b`, writing
  every result table; `results/README.md` lists each table with its run id.
- A2. A demo script in `docs/DEMO_SCRIPT.md` that walks through every area on site A, restarts the
  server midway to show that ids persist, and raises one alert of each kind to the web app and a phone.

## Parallel work that is not in this file

- The campus ground truth sprint (`docs/gt/`), which takes part of days 1 to 4.
- JEPA on campus data, after the ground truth is frozen.
