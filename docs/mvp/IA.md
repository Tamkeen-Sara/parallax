# Information architecture of the web app (Phase A, U1)

The web app is reorganised into five areas. Nothing is removed: every page and every function that
exists today has a place below, and every old address keeps working as a redirect to its new one.
This file is the checklist for U2. A page or function that is missing here is a bug in this file.

Approval: the map and the design system need Tamkeen's approval before U2 starts.

Input: the frontend audit of 7 December 2026 (25 screenshots with notes, the "Parallax frontend
audit" artifact). The last section lists its nine findings and how this map answers each.

## The five areas

| Area | Path | For | Who sees it |
| --- | --- | --- | --- |
| Monitor | `/monitor` | What is happening now: cameras, alerts, the site in 3D | viewer, operator, site_admin, admin |
| Investigate | `/investigate` | Looking into something that happened: cases, events, people, search, questions, replay | viewer (read only), operator, site_admin, admin |
| Insights | `/insights` | Patterns over time: analytics, the activity log, attire analysis | viewer, operator, site_admin, admin (attire analysis: site_admin and admin) |
| Label | `/label` | Annotation work: my queue, review, adjudication, studies | annotator, adjudicator, site_admin, admin |
| Admin | `/admin` | Running the platform: sites, users, rules, models, evaluation, training, pipeline, system | site_admin (own site, no accounts), admin |

Each area opens on a landing page that says in one line what the area is for, lists its screens
with one line each, and shows a small live summary (for example open alerts on Monitor, items
waiting on Label). The shell keeps the site switcher, the camera filter and the profile menu on
every page, and the rail shows only the areas the user's roles on the current site allow.

## Map of every existing page and function

Old paths redirect to the new ones (`<Navigate replace>`), so bookmarks and links in alerts keep
working.

### Public pages (same routes, redesigned)

| Old | Function | New |
| --- | --- | --- |
| `/` | Home page: how it works, privacy by design, the platform, who uses it, call to action | `/`, redesigned with a 3D hero of the product and no blank bands; the wording is corrected where it is out of date (face recognition is now a Re-ID channel, so "No face recognition" is removed) |
| `/signin`, `/signup` | Sign in with password or Google; request access with a requested role | same routes; the side panel shows the product instead of an abstract shape |
| `/forgot-password`, `/reset-password` | Request a reset; set a new password from a reset link | unchanged |
| Public layout | Site menu, link home | unchanged |

### Shell (every signed in page)

| Function | New place |
| --- | --- |
| Rail with the pages of the user's roles | Rail with the five areas, each expanding to its screens |
| Site picker (F3) | Shell header, as the site switcher |
| Camera filter (all cameras or one) | Shell header, unchanged; applies on Monitor, Investigate and Insights |
| "Not part of your role" page for a route the role cannot open | Unchanged |
| Not found page | Unchanged |

### Monitor

| Old | Function | New |
| --- | --- | --- |
| `/live` | Live wall: one tile per camera with the frame the server is processing, its footage time and frame rate, tracked people with ids | `/monitor/live` |
| `/live` | Play the stored evidence clip of a tile | `/monitor/live` |
| `/live` | Filter the wall by timetable (room, section, course) | `/monitor/live` |
| `/live` | Desk summary: alerts in the last hour, people in view now | `/monitor` landing page summary and `/monitor/live` |
| `/live` | Needs your attention panel: open events with acknowledge and open | `/monitor/alerts` (alert centre), also as a side panel on `/monitor/live` |
| `/live` | Alert queue: filter all or open, acknowledge, open, load more | `/monitor/alerts` |

### Investigate

| Old | Function | New |
| --- | --- | --- |
| `/cases` | Case list with a verdict filter | `/investigate/cases` |
| `/cases/:id` | Case view: verdict, confidence, explanation with cited evidence, evidence board, direct data, guardrail notes, log records | `/investigate/cases/:id` |
| `/cases/:id` | Replay a case from the log | `/investigate/cases/:id` |
| `/cases/:id` | Correct a verdict with a note (operator and above) | `/investigate/cases/:id` |
| `/events/:id` | Event: evidence frames, tracklets involved, acknowledge; the raw payload moves into a collapsed "Technical details" section | `/investigate/events/:id` |
| `/people` | People list: identity, provisional flag, first and last seen, sightings, per camera filter | `/investigate/people` |
| `/people/:gid` | Identity: sightings, trajectory across cameras, camera changes, attributes, time in view, visibility, detection | `/investigate/people/:gid`, adding the evidence per channel (face, appearance, gait) behind each identity decision |
| `/search` | Text search of sightings with match scores | `/investigate/search`, with attribute filters (clothing, colours, carried items, attire) |
| `/search` (photo mode) | Search by photo with reason, time window and Module 2 verdict (operator and above) | `/investigate/photo-search`, its own screen in the rail (operator and above) |
| `/ask` (reached as a tab of Search) | Ask the agent a question, example questions, earlier questions in the session | `/investigate/ask`, its own screen in the rail |

### Insights

| Old | Function | New |
| --- | --- | --- |
| `/activity` | Activity log: summaries per camera and window, per person entries, camera filter, expand a window | `/insights/activity` |
| `/admin/attire` | Attire analysis: reports over time, weakest evidence channel in the latest report (search attribute and evaluation slice, never an alert rule) | `/insights/attire` (site_admin and admin) |

### Label

| Old | Function | New |
| --- | --- | --- |
| `/work` | My work: progress, keys, what is assigned | `/label` landing page |
| `/review` | Review an item: proposal, playback with step and play, event range, choices, my label, not sure, undo, study condition | `/label/review` |
| `/adjudicate` | Settle disagreements: evidence, labels, final label, decision | `/label/adjudicate` |
| `/admin/annotation` | Annotation studies: create a study, results by annotator and by condition | `/label/studies` (site_admin and admin) |

### Admin

| Old | Function | New |
| --- | --- | --- |
| `/admin/overview` | Overview: accounts waiting for approval, reset requests, counters (accounts, cameras, studies, models), system health | `/admin` landing page |
| Admin tab bar (nine tabs beside the sidebar items) | Second navigation inside admin | Removed as a navigation only: every tab becomes a screen in the Admin part of the rail, so admin has one navigation |
| `/admin/users` | Users: approve, roles per site or every site, enable and disable, reset links, create an account | `/admin/users` (admin only) |
| `/admin/registry` | Model registry: bundles, versions, imported, key metrics, promotion gates | `/admin/models`, named "Models" everywhere |
| `/admin/training` | Training results: metrics reported by training, calibration | `/admin/training` |
| `/admin/eval`, `/admin/eval/:runId` | Evaluation: run all or chosen suites, runs list, run detail with suite results | `/admin/evaluation`, `/admin/evaluation/:runId`, opening on a summary of what passed, what failed and why it matters; the full metric tables stay one click away |
| `/admin/pipeline` | Pipeline tools: automatic labelling run, jobs, CVAT state, clips sent and pull back, companion prior with recorded edges and on or off | `/admin/technical/pipeline`, in a "Technical" group at the end of Admin |
| `/admin/system` | System: server, throughput per camera, latency per stage, decisions by tier, escalation and cost, event log integrity | `/admin/system` |

### Profile

| Old | Function | New |
| --- | --- | --- |
| `/profile` | Your roles per site, what you can open, sign out | `/profile` (from the profile menu), adding the theme choice |

## New screens in Phase A

These do not exist yet; they are built in U2 with the features named.

| Area | Screen | Path | From |
| --- | --- | --- | --- |
| Monitor | Site 3D view: cameras, live tracks and alerts on the MEVA model | `/monitor/site` | U2, P3 |
| Monitor | Alert centre with the five alert kinds and the lifecycle (raised, acknowledged, resolved, false alarm) | `/monitor/alerts` | P1 |
| Investigate | Events list with filters (kind, status, camera, time), the list the audit found missing | `/investigate/events` | U2 |
| Investigate | Trajectory replay of one identity across cameras, on the 3D view | `/investigate/people/:gid/replay` | P3 |
| Insights | Analytics dashboards (occupancy, flows, dwell, activity counts, unknown person rate, camera health) | `/insights/analytics` | P2 |
| Admin | Sites: the sites served, their data class, cameras and calibration | `/admin/sites` | F3 |
| Admin | Alert rules per site: kind, condition, severity, cooldown, recipients | `/admin/rules` | P1 |
| Monitor | Camera: one feed, its timeline of events and its health; opened from a tile or from the 3D view | `/monitor/cameras/:id` | U2 |
| Investigate | Watchlist: enrol a person from a photo or an existing identity, with reason and expiry; every change logged | `/investigate/watchlist` (operator and above) | P1, M1 |
| Insights | Classes: per room and class, attendance against the timetable, late arrivals and early exits, phones and heads down over the class, per person activity mix, teacher activity, room state over the day; built on synthetic data now and connected to campus data in Phase B | `/insights/classes` | P2 |
| Label | Releases: frozen label releases, their contents and the models trained on them | `/label/releases` (site_admin and admin) | P4 |
| Label | Pipeline quality: proposer and judge accuracy per label type, auto accept status, the retraining loop | `/label/quality` (site_admin and admin) | P4 |
| Admin | Results: every results table, components beside the paper's number, module tables, with run ids | `/admin/results` (admin; site_admin read only) | C, M |
| Admin | Data and jobs: datasets per site, perception caches, Kaggle run records with status | `/admin/data` (admin; site_admin read only) | D, F5 |
| Admin | Audit log: sign ins, role changes, alert decisions, corrections, watchlist changes; searchable, read only | `/admin/audit` (admin; site_admin read only for their site) | F3, P1 |
| Profile | Notifications: register this device for phone push, choose alert kinds and severities per site | `/profile/notifications` | P1 |

## Checks for U2

- Every row above has a working route, and every old path redirects (a test lists the old paths).
- Every landing page and every screen opens with one line saying what it is for and what can be
  done there (U3), and every empty state says what will appear.
- The rail and the landing pages hide what the user's roles on the current site do not allow, and
  the server enforces the same rules (F3).

## The audit's findings and how this map answers them

| Finding | Answer |
| --- | --- |
| 1. Two navigations for admin | One rail; every admin tab is a screen of the Admin area (map above) |
| 2. Features hidden inside other pages | Ask, photo search and an events list get their own screens; attire analysis moves to Insights; the trajectory gets a replay screen |
| 3. No analytics | Insights gets analytics dashboards (P2); the activity log stays as the detailed record behind them |
| 4. A crowded top bar | The shell header keeps only the site switcher, the camera filter, the footage time and the account menu; pipeline state and the live feed move to Monitor, the theme choice moves to the profile |
| 5. Developer tools as admin pages | Pipeline tools move to Admin, Technical; evaluation opens on a summary |
| 6. Pages that say little when empty | U3: every empty state explains the workflow and what will appear, with a picture of a filled screen where it helps |
| 7. Strong pages worth keeping | The live wall layout, the case page and the identity timeline keep their structure in the new areas |
| 8. One visual language, little depth | The design system of U1 sets a hierarchy (one leading panel per screen, quieter secondary blocks) and reviews the three themes |
| 9. Performance basics missing | U2: route level code splitting per area, one consolidated stylesheet built on the design tokens, the 3D view loaded only where used, the landing page readable without scroll animations |
| Roles were global (Users) | Done in F3: roles per site, with viewer and site_admin |

## Design decisions (Tamkeen, 8 December 2026)

- Colour: keep the current theme (warm paper, maroon accent, dark green rail, serif headings) and its
  three variants. The design system refines hierarchy, spacing and components on top of it; it does not
  change the palette.
- 3D in three places only, where it carries information: the Monitor site view, the trajectory replay
  and the landing page hero. Working screens never wait on 3D.
- Motion everywhere else, so the app does not feel static: page and panel transitions, numbers that count
  to their value, charts that draw in, live tiles and alert cards that enter and settle, skeleton loading
  instead of blank space. Motion is short (150 to 300 ms), never blocks input, and is switched off under
  prefers-reduced-motion.
- Monitor, Alerts is designed for phones first, installable as a web app, because guards receive alerts there.

## Mockups

The approved look lives on the design canvas "Parallax redesign: five areas"
(https://claude.ai/artifact/JNyntAaLxCD9UsBVSNBzA1): Monitor live with the site in 3D, Alerts on a phone,
Insights analytics, Insights classes, Investigate case, trajectory replay, Label review, Admin evaluation,
the landing hero and the three themes. The source of every board is in `docs/mvp/reference/canvas/`
(the real footage copy, https://claude.ai/artifact/6irJxSZ1iBYJBk6b5Yq5aq, with real SEECS frames and camera
names). The motion and 3D references are `docs/mvp/reference/hero3d.html` and `seecs3d.html`, with real
footage versions `hero3d_real.html` and `seecs3d_real.html` (media from `scripts/viz/clip_media.py`). Sage is
the default theme. Screens not drawn there follow the same rail, header, panel hierarchy and tokens.
