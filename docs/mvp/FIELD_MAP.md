# Field map: every displayed value and what produces it

Task S2 of `PHASE_A_SPEC.md`. For every page of the web app this file lists what the page shows,
the API route that serves it, and the code that produces the value. Each producer is marked:

- **real**: computed by a trained model, a measured rule, or a record an operator made.
- **stand-in**: a placeholder that keeps the platform runnable until the real producer exists.
- **missing**: the page shows a field that nothing produces yet.
- **obsolete**: a field left over from an earlier design.

Routes are relative to `parallax/api/`. A route takes `?site=<site id>` to choose the site, so the
same page reads site A (`meva_a`), site B (`chirla_b`) or the classes site. The mechanical part of
this map (page to route to handler) was produced with a script over `frontend/src` and the route
decorators; every call the frontend makes resolves to a route that exists.

## Status on 11 December 2026 (updated after the site B cache)

| Item | Status | Where |
|---|---|---|
| Event page printed the event payload as raw JSON | fixed: labelled facts (`eventFacts` in `frontend/src/util.ts`) | Event page |
| Evaluation pass marks without a reason; "None" for metrics with no mark | fixed: every pass mark in `configs/suites` has a reason, gated metrics and the rest are shown apart, and each run opens with a summary | Evaluation |
| "Change vs pinned" only for metrics that regressed | fixed: the runner stores the pinned version's metrics, so every metric shows its change | Evaluation |
| Training and Registry reading an empty registry on the laptop | fixed earlier: the server reads the real registry and `results/` | Models, Training |
| Live wall asked for frames of cameras whose recording had not started and logged 404s | fixed: such a camera answers 204 and the tile says it is waiting for footage | Live wall |
| Site B detector and pose were ground-truth sidecar files | fixed: site B replays an RF-DETR and RTMPose cache built on Kaggle, and its health lists no stand-in | Every site B page |
| Site B agent configured for a hosted API | fixed: the local Qwen3 model, as on site A | Ask, Cases |
| The web app ignored `?site=` in the page address, so a link to site B opened site A | fixed: the address chooses the site | Every page |

## Monitor

| Page | Field | Route | Producer | Status |
|---|---|---|---|---|
| Live wall `/monitor/live` | Camera tiles | `/api/snapshot/{camera}`, `/api/cameras` | `live/runtime.py` latest frame per camera | real |
| | Boxes, ids on tiles | websocket `tracks` | perception (RF-DETR, ByteTrack, RTMPose) then `modules/reid` | real on both sites |
| | People in view now | websocket `tracks` | `modules/reid/module.py` verdicts (known, unknown, ambiguous) | real |
| | Open alerts | `/api/events`, websocket `event_update` | `modules/anomaly/module.py` Tier 1 and Tier 2, `alerts/engine.py` | real |
| | Tier counts, frame rate | `/api/metrics/live` | `live/runtime.py` metrics | real |
| Alerts `/monitor/alerts` | Alert list, severity, status, acknowledgement | `/api/events`, `POST /api/events/{id}/ack` | anomaly module, cascade; ack writes the store and the log | real |
| Site view `/monitor/site` | Camera positions, live tracks | `/api/spatial/layout`, websocket | `spatial_routes.site_layout` from the site file | real |
| Camera `/monitor/cameras/:id` | Frames processed, newest frame, processing time | `/api/cameras`, `/api/metrics/live` | runtime metrics | real |
| | Events on this camera | `/api/events?camera_id=` | anomaly module | real |

## Investigate

| Page | Field | Route | Producer | Status |
|---|---|---|---|---|
| People `/investigate/people` | Identity list, first and last seen, cameras | `/api/identities` | `modules/reid/gallery.py` | real |
| Person `/investigate/people/:gid` | Picture strip, tracklets, scores with their channel | `/api/identities/{gid}` | reid module, evidence crops (full resolution on site A) | real |
| Replay `/investigate/people/:gid/replay` | Path across cameras in 3D | `/api/identities/{gid}/path`, `/api/spatial/layout` | `spatial_routes.path` from tracklets | real |
| Cases `/investigate/cases` | Case list, verdict, status | `/api/cases` | `orchestrator/agent.py` | real with the local Qwen3 model; cases made by the scripted fallback say `scripted-offline-planner` |
| Case `/investigate/cases/:id` | Claims, evidence, verification, replay | `/api/cases/{id}`, `/api/cases/{id}/replay` | agent, `orchestrator/board.py`, hash-chained log | real |
| Event `/investigate/events/:id` | Kind, camera, times, score, tier | `/api/events/{id}` | anomaly module | real |
| | What the detector measured | same | event payload, written as labelled facts | real |
| Events `/investigate/events` | Event history with filters | `/api/events` | anomaly module | real |
| Search `/investigate/search` | Ranked people for a sentence | `POST /api/search` | `search/text_image` bundle (CLIP ViT-B/16 on RSTPReid) | real |
| Photo search `/investigate/photo-search` | Ranked people for a photo | `POST /api/search/image` | reid appearance bundle | real |
| Watchlist `/investigate/watchlist` | Watched ids, history | `/api/watchlist`, `/api/watchlist/history` | `alerts` store records made by operators | real |
| Ask `/investigate/ask` | Agent answer with cited evidence | `POST /api/ask` | agent | real with the local model; fallback is labelled |

## Insights

| Page | Field | Route | Producer | Status |
|---|---|---|---|---|
| Analytics `/insights/analytics` | Catalogue and each analytic | `/api/analytics`, `/api/analytics/{name}` | `analytics_routes.py` over store records | real |
| Classes `/insights/classes` | Timetable, attendance per class | `/api/timetable`, `/api/analytics/{name}` | `timetable_routes.py`, activity log | real on the classes site; other sites say they have no timetable |
| Activity `/insights/activity` | Per camera windows, per person entries | `/api/activity` | `live/activity.py` | real |
| Attire `/insights/attire` | Attire slices for evaluation | `/api/analysis/attire` | search attributes; an evaluation slice, never an alert rule | real |

## Label

| Page | Field | Route | Producer | Status |
|---|---|---|---|---|
| Review `/label/review` | Next item, its crops | `/api/annotate/next`, `/api/evidence/...` | `pipelines/annotation/review_service.py` | real |
| Adjudicate `/label/adjudicate` | Disagreements | `/api/annotate/disagreements` | annotation pipeline | real |
| Releases `/label/releases` | Dataset releases and datasheets | `/api/label/releases` | `label_routes.py`, store kind `dataset_release` | real |
| Quality `/label/quality` | Annotation engine measurements | `/api/label/quality` | `results/annotation_engine.json` | real |

## Admin

| Page | Field | Route | Producer | Status |
|---|---|---|---|---|
| Overview `/admin` | Waiting accounts, components in production | `/api/users`, `/api/registry` | auth store, bundle registry | real |
| Users `/admin/users` | Accounts, roles, sites | `/api/users`, `/api/sites` | `auth.py` | real |
| Models `/admin/models` | Versions, production pin, gate verdicts | `/api/registry`, `POST .../gate` | `core/bundle.py` registry, evaluation gate | real |
| Training `/admin/training` | Training runs and their metrics | `/api/training/results` | bundle manifests and `results/` tables | real |
| Evaluation `/admin/evaluation` | Run summary, gated metrics with pass mark and reason, monitors, change vs pinned | `/api/eval/runs`, `/api/eval/suites` | `pipelines/evaluation/runner.py`, `configs/suites` | real |
| Pipeline `/admin/technical/pipeline` | Pipeline jobs | `/api/pipeline/jobs/...` | data, training and evaluation pipelines | real |
| System `/admin/system` | Live metrics, log chain check | `/api/metrics/live`, `/api/log/verify` | runtime, `core/eventlog.py` | real |
| Alert rules `/admin/rules` | Rules, test buttons | `/api/alert-rules`, `POST /api/alerts/test-signal` | `alerts/engine.py` | real |
| Results `/admin/results` | Every results table | `/api/training/results` | `results/*.json` | real |
| Sites `/admin/sites` | Site file, cameras, models | `/api/admin/site` | `admin_routes.site_details` | real |
| Data `/admin/data` | Datasets, Kaggle runs | `/api/admin/data` | `admin_routes.data_details` | real |
| Audit `/admin/audit` | Log records by group | `/api/admin/audit` | hash-chained event log | real |

## Profile and public pages

| Page | Field | Route | Producer | Status |
|---|---|---|---|---|
| Profile `/profile` | Account, role, sites | session | `auth.py` | real |
| Notifications `/profile/notifications` | Severities and channels, push devices | `/api/alerts/my-notifications` | `alerts/delivery.py` | real; phone push waits on the Firebase project |
| Home `/` | Cameras, recent events, identities | `/api/cameras`, `/api/events`, `/api/identities` | as above | real |

## How this map stays true

The page audit (`scripts/ui_audit.py`, task S4) opens every page above as every role and fails on
placeholder text, the stand-in banner, console errors and failed API calls. A new page or field
should be added here in the same commit that adds it.
