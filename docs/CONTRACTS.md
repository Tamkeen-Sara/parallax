# Interface contracts

This file fixes the interfaces between parts that are built by different people. Change it
only deliberately, and update every side of a contract in the same commit.

## 1. Shared spine (`parallax/core`)

- `schemas.py` holds every record type. The **tracklet id** (`<camera_id>:<local_track_id>:<start_frame>`) is
  the join key between modules. **Event ids** (`ev-` plus 12 hex) are a hash of the camera, the kind,
  the footage time and the coarse box position, and an event's **case id** (`case-` plus 12 hex) is a
  hash of its event id, so the same footage always gives the same ids (`parallax/core/ids.py`).
  Operator questions, corrections and uploads keep random ids.
- `store.py` is the shared store: `put/get/query` for JSON documents by `kind`, and
  `add_vector/search` for vectors by `collection`. Every row and every JSON document carries a
  **`site_id`**, the `site_id` (or older `site`) of the site file that opened the store, and every
  read and write is limited to that site, so several sites can share one database without seeing
  each other. Accounts are global: the kinds `user`, `session`, `auth_failure`, `password_reset` and
  `reset_request` are stored under the site id `*` and read through `Store.accounts`. A database made
  before sites existed is migrated when it is first opened, and its rows take the opening site's id.
  The schema is owned by the Alembic revisions in `parallax/core/migrations` (0001 documents and
  vectors, 0002 sites, 0003 pgvector, 0004 text without length limits); `Store` upgrades on open, and a change to the tables is a new
  revision plus the matching table definition in `store.py`, which a test keeps equal. Two backends
  behave the same: SQLite (default; vectors searched with NumPy) and PostgreSQL with pgvector
  (`postgresql://` url; vectors ranked by cosine distance in the database). `search` returns the
  `k` best vectors of the query's size, best first, ties broken by key.
  Document kinds in use: `tracklet`, `identity`, `event`, `case`, `activity`, `correction`, `eval_run`, `dataset_release`, `training_run`, `companion_edge` and `gallery_state` (Module 2 only, never served by the API), `track_boxes`, `attire_tag` and `analysis_report` (the evaluation side only, never read by decision code).
  Vector collections in use: `reid_tracklet` (Module 2 aggregated appearance per tracklet), `search_tracklet` (Module 3 text-searchable vector per tracklet).
- `eventlog.py` is the hash-chained append-only log. Every pipeline writes its significant steps here.
- `bundle.py` is the model bundle contract and the artifact registry (standard library only).
- `context.py` bundles settings, store, log, registry and bus into one `Context` object.

## 2. Model bundles

A bundle is a folder or zip with `manifest.json`, weight files, `eval.json`, `calibration.json`.
`export_bundle()` writes one; `Registry.import_bundle()` validates and stages one;
the evaluation gate promotes it to production; modules load the production version through
`Context.bundle_dir(module, component)`.

Every manifest carries a licence tag in `licence.tag`: `product` when the code, the weights and
the training data all allow commercial use, `research` otherwise. A manifest without the tag is
rejected at import, and `export_bundle(licence_tag=...)` defaults to `research`. The site's
`build` setting (or `parallax serve --build`) chooses which bundles may load: the research build
loads any bundle, and the product build refuses any bundle not tagged `product` with an error
that names it. `parallax bundle tag` sets the tag on versions imported before tags existed.

Accepted `(module, component)` pairs and frameworks are listed in `KNOWN_COMPONENTS` in
`parallax/core/bundle.py`. What each runtime adapter expects:

| Key | Framework | Expected `io` | Expected `preprocess` | Calibration keys used |
|---|---|---|---|---|
| `reid/appearance` | onnx | `input` (name), `output` (name), `embedding_dim` | `input_size` [H, W], `mean`, `std`, `color` | `tau_accept`, `tau_reject`, `margin_ambiguous`, `camera_norm_lambda` |
| `reid/gait` | onnx or numpy | `input`, `output`, `embedding_dim`, `sequence_length`, `keypoint_format` (coco17) | none | `gait_tau` |
| `search/text_image` | onnx | `image_model` file, `text_model` file, `tokenizer` file, `embedding_dim` | image `input_size`, `mean`, `std` | `min_score` |
| `search/attributes` | onnx | `model` file, `input` (name), `attributes` (every output in order), `search_attributes` (attribute to the words a query uses) | `input_size`, `mean`, `std`, `resize_mode` | `thresholds` (one per search attribute) |
| `anomaly/fall` | onnx or sklearn | `features` (name of the feature recipe), `window_seconds` | none | `threshold`, `persistence_windows` |
| `anomaly/aggression` | onnx or sklearn | `features`, `window_seconds` | none | `threshold`, `persistence_windows` |

ONNX appearance models take `float32[N, 3, H, W]` normalised images and return `float32[N, D]`
embeddings; the runtime L2-normalises them.

## 3. Module interface (`parallax/modules/base.py`)

```python
class Module:
    name: str
    def load(self, ctx) -> None
    def on_frame(self, frame: FrameContext) -> list[Event]       # Tier 1, every sampled frame
    def on_tracklet_closed(self, tracklet: TrackletData) -> None  # when a person leaves a camera
    def tools(self) -> list[ToolSpec]                             # functions the orchestrator may call
    def status(self) -> dict                                      # shown in the admin registry view
```

`FrameContext.channels` carries the extra per-person channels of the frame by name, in the cache's
form `{rows, vecs, scores?}` (rows index `persons`). The live runtime fills it from
`PerceptionResult.channels`, which `CachedPerception` copies from the served cache frame. Module 2
reads `face` from it: `TrackletData.face` is the mean of a tracklet's clear faces (score at least
`reid.face_min_score`, at least `reid.face_min_count` of them) and `face_reliability` its trust from 0
to 1. `ChannelScores` reports `face` and `face_weight` beside appearance and gait, and the route
`face-led` when the face carried the match. The channel weighs nothing until a site sets
`reid.face_weight_max` above 0.

## 4. Evaluation suites

A suite is a YAML file in `configs/suites/`. The runner loads every suite, calls the evaluator
named in `evaluator` (a dotted path to a function `fn(ctx, suite: dict, bundle_dir: Path | None) -> dict`),
compares each metric to `pass_marks`, and writes an `eval_run` document plus a Markdown and
JSON report in `runs/eval/<run_id>/`.

```yaml
name: reid-retrieval-market1501
module: reid
component: appearance
evaluator: parallax.pipelines.evaluation.evaluators.reid_retrieval
data: {format: market1501, root: data/market1501}
metrics: [rank1, mAP]
pass_marks: {rank1: ">=0.80", mAP: ">=0.65"}
gate: true            # counts toward promotion of a new bundle
regression_tolerance: 0.01
```

## 5. HTTP API (FastAPI, prefix `/api`)

| Method and path | Returns |
|---|---|
| `GET /api/sites` | `[{site_id, data_class, cameras, roles, home}]`: the sites served here on which the caller holds a role, with those roles |
| `GET /api/health` | `{status, site, site_id, data_class, cameras, uptime_s, running, sim_time}` |
| `GET /api/cameras` | `[{camera_id, name, location, site, fps, frames, running, frame_ts, frame_idx, mode}]`; `frame_ts` and `frame_idx` are the footage time and number of the newest frame the server processed |
| `GET /api/stream/{camera_id}` | MJPEG stream of annotated frames (boxes, global ids) |
| `GET /api/snapshot/{camera_id}` | latest annotated JPEG, with headers `X-Frame-Ts` and `X-Frame-Idx` |
| `GET /api/events?status=&camera_id=&limit=` | `[Event]` newest first |
| `GET /api/events/{event_id}` | `Event` |
| `POST /api/events/{event_id}/ack` body `{operator}` | `Event` |
| `GET /api/cases?limit=` | `[Case]` |
| `GET /api/cases/{case_id}` | `{case: Case, log: [records]}` |
| `POST /api/cases/{case_id}/correct` body `{verdict, note, operator}` | `Correction` |
| `GET /api/cases/{case_id}/replay` | `{ok, original_verdict, replayed_verdict, records_checked}` |
| `POST /api/ask` body `{question}` | `Case` (the agent's answer to an operator question) |
| `GET /api/identities?limit=` | `[{global_id, provisional, sightings, cameras, first_seen, last_seen, thumb_ref, outfits, days}]` |
| `GET /api/identities/{global_id}` | `{identity, trajectory: [Tracklet]}` |
| `GET /api/tracklets?camera_id=&global_id=&limit=` | `[Tracklet]` |
| `POST /api/search` body `{query, camera_id?, ts_from?, ts_to?, k?}` | `{parsed, results: [{tracklet_id, global_id, camera_id, ts, score, thumb_ref, matched}]}` |
| `POST /api/search/image` multipart `photo` or `tracklet_id`, `reason`, `ts_from`, `ts_to`, `camera_ids?` (comma separated), `k?` | `{results: [{tracklet_id, score, camera_id, ts, end_ts, thumb_ref, clip_url, module2_verdict, module2_id}], searched_tracklets, window, faces_masked, logged, score_meaning, embedder}`. Operators, site administrators and administrators only. Faces are masked before embedding, a reason and a window are required (422), calls are limited per user (429), and every call is written to the event log as `search_by_image` |
| `GET /api/activity?camera_id=&limit=` | `[ActivitySummary]` |
| `GET /api/evidence/{ref}` | JPEG evidence image |
| `GET /api/registry` | registry entries |
| `GET /api/eval/runs` and `GET /api/eval/runs/{run_id}` | evaluation runs |
| `GET /api/analysis/attire?limit=` (administrators only) | `{interval_minutes, limit_note, reports: [analysis_report]}` newest first |
| `GET /api/log/verify` | `{ok, records, broken_at}` |
| `GET /api/metrics/live` | `{fps, frames, tier_counts, escalation_rate, latency_ms, api_cost_usd, queue, dropped, mode}`; `dropped` counts frames skipped in realtime mode and is always 0 in replay mode |
| `GET /metrics` | Prometheus text format for one site (`?site=<id>`): `parallax_up`, `parallax_camera_fps{camera}`, `parallax_camera_frames_total{camera}`, `parallax_stage_latency_ms{stage}`, `parallax_tier_total{tier}`, `parallax_escalation_rate`, `parallax_case_queue`, `parallax_cases_total`, `parallax_alerts_total`, `parallax_reid_threshold{which}`, `parallax_reid_identities`, `parallax_model_info{module,component,name,version,licence,source}` (always 1) and `parallax_monitor{name}`, each with a `site` label. Opens to an operator session or to the bearer token of `PARALLAX_METRICS_TOKEN` or `PARALLAX_METRICS_TOKEN_FILE` |

### Sites and roles

One server may serve several sites (`parallax serve --site a.yaml --site b.yaml`). Every route,
the WebSocket included, takes an optional **`site`** query parameter. Without it the request goes to
the site in the `parallax_site` cookie, which the web app sets when the operator switches site, and
otherwise to the first site. An unknown site answers 404 (the WebSocket closes with code 4404).

An account's `roles` is a map from site id to roles, for example
`{"meva_a": ["operator"], "*": ["viewer"]}`, where `*` means every site. A plain list, as older
accounts hold, means those roles on every site. The roles on a site are that site's roles plus the
`*` roles. `/api/auth/me` returns `{pseudonym, roles, site, site_roles}`, where `roles` are the
effective roles on the requested site and `site_roles` is the whole map.

| Role | May |
|---|---|
| `viewer` | read every screen of the site (GET) and run text search; no photo search, acknowledgements, corrections or questions to the agent |
| `operator` | the live wall, events, cases, search (photo search included), questions to the agent |
| `annotator`, `adjudicator` | the review and adjudication screens |
| `site_admin` | everything on that site (it includes viewer, operator, annotator and adjudicator) except the accounts |
| `admin` | everything on every site, and the accounts (`/api/users`); granted only for `*`, and given for one site it counts as `site_admin` there |

An account without a role on a site gets 403 from every route of that site, so an operator of
one site sees nothing of another. `POST /api/users/{pseudonym}/roles` body `{roles, site?}` sets the
roles on one site (`*` by default) and keeps the others; a map replaces all of them.

WebSocket `GET /ws` pushes `{topic, data}` messages. Topics: `tracks`, `event`, `event_update`,
`alert`, `alert_raised`, `alert_update`, `alert_notice`, `case`, `identity`, `activity`, `metrics`.

`tracks` data: `{camera_id, ts, frame_idx, tracks: [{local_track_id, bbox: [x1,y1,x2,y2], global_id, label, verdict, tentative}]}`.
`alert` data: `{event_id, kind, severity, camera_id, location, ts}` (text only, never images or faces).
`alert` stays the live wall's message for anomaly alerts, keyed by the event. `alert_raised` and
`alert_update` carry the full alert document of every kind (below); `alert_notice` names the
recipients of the web channel.

### Alerts (Phase A P1, `parallax/alerts`)

Modules never alert. They and two monitors produce signals `{kind, camera_id, ts, subject, source,
facts, refs}`; the engine evaluates the site's enabled rules of that kind and raises alerts.

| Kind | Produced by | Facts a rule reads |
| --- | --- | --- |
| `anomaly` | Module 1 and the agent, on every event status and on the confident outcomes | `event_kind`, `outcome` (an event status, or `confirmed` and `abnormal`), `score` |
| `identity` | Module 2, on every decision | `global_id`, `verdict` (only `known` matches), `score`, `route`, and `on_watchlist`, set by the engine |
| `movement` | `MovementMonitor`, per frame, from each movement rule's zone | `rule_id`, `type` (`zone_entry`, `loitering`, `wrong_way`, `after_hours`) |
| `analytics` | the activity log, per camera window | `metric` (`occupancy`, `events`), `value` |
| `health` | `HealthMonitor` and the feeds | `check` (`offline`, `frozen` with `seconds`, `dropped_frames` with `rate`) |

A rule (store kind `alert_rule`): `{rule_id, name, kind, condition, severity, cooldown_s, recipients:
[{pseudonym | role, channels: [web, push], min_severity}], enabled, updated_by, updated_at}`. A
condition or name that uses attire is refused (`check_no_attire`, built from the clothing attributes
of the label schema). An identity rule names `identities`, sets `watchlist: true` (anyone on the
watchlist whose entry has not expired), or both. A new site is seeded from `alerts.rules` or the
defaults (confirmed anomalies, watchlist sightings, camera offline, camera frozen). Cooldowns run on footage time; a cooldown of 0 alerts once per subject.

An alert (store kind `alert`, status = state): `{alert_id, site_id, rule_id, rule_name, kind,
severity, camera_id, location, ts, subject, source, refs, facts, state, history, delivery}`. Its id is
a hash of rule, camera, subject and footage time, so footage played again raises nothing twice.
States: `raised`, then `acknowledged`, then `resolved` or `false_alarm`; each step is logged
(`alert_raised`, `alert_acknowledged`, `alert_resolved`, `alert_false_alarm`) with who and when. A false
alarm also stores a `feedback` document for the source module with the alert's refs and the note.

Routes: `GET /api/alerts?state=&kind=&camera_id=`, `GET /api/alerts/summary`, `GET /api/alerts/{id}`
(the alert and its log), `POST /api/alerts/{id}/acknowledge|resolve|false-alarm` body `{note?}`
(operator; a step that is not allowed answers 409), `POST /api/alerts/push-tokens` body `{token,
platform}` (viewer and up), `GET|POST /api/alert-rules`, `PUT|DELETE /api/alert-rules/{id}` and
`POST /api/alerts/test-signal` (site_admin and admin; a scripted signal, logged as
`alert_test_signal`).

Notification choice (store kind `notify_pref`, one per pseudonym and site): `{pseudonym, kinds,
min_severity, updated_at}`. It only narrows what a rule's recipients already allow; with no document a
person receives every alert a rule sends them. `GET /api/alerts/my-notifications` returns `{pseudonym,
site, push: {available, reason}, devices: [{token_id, platform, registered_at}], preference, kinds,
severities}` (the device token itself is never returned); `PUT` with `{kinds, min_severity}` saves
the choice (`notify_pref_saved`); `DELETE /api/alerts/push-tokens/{token_id}` removes one of the
caller's own devices (`push_token_removed`; another person's device answers 404). Viewer and up.

The watchlist (store kind `watchlist_entry`, one per identity): `{global_id, reason, expires_at, via:
identity | photo, added_by, added_at, updated_by, updated_at}`. It holds no picture; enrolling from a
photo means photo search found the identity first. The reason may not use attire. `expires_at` is
wall clock time, at most `alerts.watchlist_max_days` (default 90) ahead; an expired entry stays
listed but no longer matches. Each change is logged (`watchlist_added`, `watchlist_changed` with
`changed: {field: {from, to}}`, `watchlist_removed` with an optional note). Routes, operator and up,
hidden from viewers: `GET /api/watchlist` (`{entries[+active], max_days, rules, now}`, where `rules`
are the enabled identity rules that use the watchlist), `GET /api/watchlist/history?global_id=`,
`POST /api/watchlist` body `{global_id, reason, expires_at, via?}` (404 for an unknown identity),
`PUT /api/watchlist/{global_id}` body `{reason?, expires_at?}`, `DELETE /api/watchlist/{global_id}?note=`.

Delivery: web through the bus; push through Firebase Cloud Messaging HTTP v1 (`alerts.push`,
`alerts.fcm_project_id`, `alerts.fcm_credentials_file`). A public site's notification names the rule,
severity and location. On a campus site the notification is a fixed text with the alert id only (team decision of 7 December
2026; `alerts.push_on_campus: false` turns push off there). Never an image.

### Label releases and pipeline quality (Phase A P4, `parallax/api/label_routes.py`)

Site administrators and administrators. `GET /api/label/releases` lists the `dataset_release`
documents, newest first: `{release_id, name, purpose, working (id ends in @working), counts,
allows_public_release, manifest, dir, stages, models: [{key, version, name, production}],
models_note}`. A model is linked to a release when its manifest's `training.datasets` (or
`training.release_id`) names the release id or its dataset name. `GET /api/label/releases/{id}`
adds `datasheet` (the release's `datasheet.json`, or null). `GET /api/label/quality` returns
`{file, engine (results/annotation_engine.json), engine_note, retraining (store kind
retraining_loop), retraining_note}`; review columns from a simulated annotator carry
`simulated_review` and are shown apart, never as results.

### Sites, data and audit (`parallax/api/admin_routes.py`, `/admin/sites`, `/admin/data`, `/admin/audit`)

Site administrators and administrators, read only. `GET /api/admin/site`: `{site, data_class, timezone,
records_only, cameras: [{camera_id, name, location, source: file | stream | records only, recordings,
first, last}], perception: {detector, pose, sample_fps, cache}, calibration: {loaded_at, source, values,
embedder, gait, configured_file}, agent: {provider, model, fallback}}`; the calibration comes from the
newest `module_loaded` record of Module 2, so it is the one loaded. `GET /api/admin/data`:
`{recordings: {files, present, bytes, streams, missing, days}, perception_cache: {present, bytes,
modified, name} | null, store: {backend, counts}, kaggle_runs: [...], checked_at}`, with the Kaggle
run records of `runs/kaggle/*/run.json`. On a campus site `missing`, the cache `name` and the
calibration file name are null or true: no recording or cache name is ever returned. `GET
/api/admin/audit?group=&q=&limit=` returns `{total, records: [{seq, ts, kind, group, actor, payload}],
groups}`, newest first, holding only people's actions (groups `sign_in`, `accounts`, `alerts`,
`corrections`, `watchlist`, `notifications`).

### Results (`GET /api/training/results`, shown at `/admin/results`)

Site administrators and administrators. Returns `{models, reports}`. `reports` holds one entry per
file of `results/`, each `{file, title, module?, description?, source?, tables: [{title?, columns,
rows}], notes: [sentence]}`. A file that keeps one table as top level `columns` and `rows`
(`components.json`) arrives with that table as the only entry of `tables`. `notes` limit how the
numbers may be read and are always shown with them.

### Analytics (Phase A P2, `parallax/analytics`)

`GET /api/analytics` lists the analytics with `source` and `ground_truth` for each, the stored data
range (tracklets and the campus record kinds), whether the site has truth (`analytics.truth_dir`) and
`synthetic` (`analytics.synthetic`: the records were invented by `parallax demo classes`, every
screen says so, and nothing on the site is a result). `GET /api/analytics/{name}` takes
`ts_from`, `ts_to` (site seconds; both empty means all stored data), `camera_id` and, for occupancy,
`bin_s`. Operator role and up.

Every result carries `analytic`, `title`, `unit`, `site_id`, `ts_from`, `ts_to`, `source`,
`ground_truth` and `rows`. A person is counted by pseudonymous id, or by tracklet when Module 2 gave
no id.

| Name | Rows | Extra fields |
|---|---|---|
| `occupancy` | `camera_id, bin_start, bin_end, people` | `peak_per_camera`, `peak_hours`, `hours`, `truth_check` (per MEVA clip: labelled actors as a lower bound beside measured people) |
| `flows` | `from_camera, to_camera, moves, people, median_transit_s, min_transit_s` | `identities` |
| `dwell` | `zone, cameras, visits, mean_s, median_s, p90_s, max_s` | `visit_gap_seconds`, `zones_from` |
| `activity_counts` | `camera_id, kind, count` (Module 1 events) | `labelled` (MEVA activities per camera), `matched_kinds`, `matched_note` |
| `unknown_rate` | `camera_id, known, unknown, ambiguous, undecided, unknown_rate, unknown_rate_note` | `site` (the same for the whole site) |
| `camera_health` | `camera_id, recordings, observed_s, windows, feeds_dropped, health_alerts` | `window_seconds` |

A value that cannot be computed is null together with a `*_note` sentence that says why.

The campus set (`parallax/analytics/campus.py`, `set: campus` in the catalogue) reads four record
kinds, written only through `record_behaviour`, `record_scene`, `record_passage` and
`record_notable`, which accept the label values of `parallax/pipelines/gt/labels.py` and nothing else
(a record's `producer` is `human`, `model`, `rule` or `synthetic`). In `room_state` a scene record
holds for at most `analytics.scene_hold_seconds` (default 1800), so a night without records is not
counted as an empty room:

| Kind | Fields |
|---|---|
| `behaviour` | `camera_id, ts, person` (pseudonym), `role` (student, teacher), `posture`, `activity`, `teacher_activity`, `objects` (bag, backpack, laptop), `producer` (human, model, rule), `ref` |
| `scene_state` | `camera_id, ts, room_state, lighting, quality, producer, ref` |
| `passage` | `camera_id, ts, person, direction` (in, out), `producer, ref` |
| `notable` | `camera_id, ts, ts_end, family, producer, ref` |

Analytics: `attendance`, `punctuality`, `phones_and_heads_down`, `teacher_activity` and `object_share`
take `section` or `room` and report one row per timetabled class (slot occurrence in the cameras of
its room); `activity_mix`, `room_state`, `unusual_events` and `recognition_by_attire` take `camera_id`;
`corridor_flows` uses the corridor and entrance cameras of the room map. Without a timetable a class
analytic returns no rows and a `rows_note`. Thresholds: `analytics.class_bin_seconds` (120),
`late_after_seconds` (600), `early_exit_seconds` (600). Attire appears only as an evaluation slice in
`recognition_by_attire`. No analytic infers emotion, attention or intent.

### Trajectories (Phase A P3, `parallax/spatial`)

A site's `spatial` block maps camera ids to KRTD camera models in one east, north, up frame in
metres, with the frame's origin (`origin_lat`, `origin_lon`) and the ground height (`ground_z_m`). A
ground path is computed from the `track_boxes` Module 2 stores for every tracklet: the bottom centre
of each box is undistorted, cast as a ray and met with the ground plane; points behind the camera or
beyond `max_range_m` are dropped, and the path keeps the median point of every `path_step_s`.
Nothing is projected in the live pipeline, so any replayed store can be read.

`GET /api/identities/{global_id}/path?ts_from=&ts_to=` returns `segments` (tracklet id, camera, start
and end, verdict, thumbnail, `clip` as an `/api/clip?tracklet_id=` link, and `ground_path` as a list of
`ts`, `east`, `north`, `lat`, `lon`, or null on a camera without a model), `moves` between cameras
(`from_camera`, `to_camera`, `left_ts`, `arrived_ts`, `transit_s` and both tracklet ids), the
`cameras` seen, `ground_segments`, a `ground_note` when some sightings have no ground path, and its
`source`. It is 404 for an unknown identity and 409 when a camera model cannot be read.
`GET /api/spatial/cameras` returns each modelled camera's ground position, height above the ground,
compass bearing of its view, latitude and longitude, and the configured cameras `without_model`.

`GET /api/spatial/layout` is the site as the 3D view (Monitor, Site in 3D) draws it: `kind` (`krtd` or
`plan`), `cameras` with `camera_id`, `name`, `x`, `z`, `height_m` and `yaw_rad` in metres in the scene's
frame (x east, z south; a camera looks along `(-sin yaw, 0, -cos yaw)`), `plan` (floors, walls with door
gaps, rooms and labels, or null), `without_position` and `source`. Positions come from the KRTD models
after the frame rotation, or from the floor plan named by `spatial.layout_file`
(`configs/sites/layouts/seecs_plan.json` for SEECS until the scans arrive). Each camera also carries
`on_site`, false for a camera the plan places but the site does not stream (it has no feed). Where a
site's camera ids differ from the plan's, `spatial.layout_ids` maps site id to plan id, and the layout
reports the site id. It is 409 when a model or the plan cannot be read, or when `layout_ids` names a
camera the plan does not place. Where `spatial.site_mesh` names a buildings GLB that is on disk, the
layout carries `mesh: {url, y_offset_m, credit}` and `GET /api/spatial/mesh` serves the file
(`model/gltf-binary`, 404 without one); a configured file that is missing gives `mesh: null` and a
`mesh_note` saying so. The GLB is already in the scene frame; the view places each person on the lowest
mesh surface under them. On the live feed, each track of a `tracks` message on a modelled camera
carries `ground: [east, north]` in metres when its foot point lands on the ground, so the 3D view
places people without projecting anything in the browser.

`spatial.frame_rotation_deg` turns the models' frame into true east and north before anything is
returned. MEVA site A needs 180 degrees: projected as published, no ground path met a GPS logger.

Transition times. `parallax spatial transitions --site <file>` learns, from the stored tracklets, every
direct move of one identity between two different cameras (a gap from 0 to `--max-gap-s`, 600 by
default) and writes `spatial.transitions_file`: per directed camera pair the moves, minimum, 5th
percentile, median and 90th percentile, and `floor_s` (the 5th percentile, set only with at least
`--min-moves` moves). Module 2 loads the file at start, logs `reid_transit_prior` with its sha1, and
treats a candidate identity as infeasible when it would have crossed a pair faster than
`floor_s - spatial.transition_slack_s`. A pair without a floor never forbids anything.

Evaluation. `parallax spatial evaluate --site <file> --out results/trajectory.json` matches every
ground path to the GPS logger nearest to it over the path (within `--match-radius-m`; the logger is
interpolated across at most 12 seconds, since MEVA loggers record every 10 seconds) and reports the
matched share, the median distance, and a control: the same matching with the GPS clock shifted by five
minutes. It learns transits before the second day and reports the error of the held out moves against
the learned pair medians, and how many held out moves had both ends matched to the same logger. GPS
times are UTC and platform timestamps are true Unix times, so the two are compared without a shift.

## Time

Every timestamp a module sees (`Frame.ts`, observations, tracklets, events, activity entries)
is corrected time: the recording's start time, plus the frame offset, plus the camera's
`clock_offset_s`. Offsets are set per camera in the site's clock offsets file
(`clock_offsets_file`, for the campus `configs/sites/campus_clock_offsets.yaml`). A module never
applies an offset itself. `Frame.recorded_ts` is the time on the camera's own clock and is used
only to key the perception cache, so changing an offset never invalidates a cache. The footage
index records each video's offset and corrected start time.

Every timestamp is a true Unix time. A site file declares `timezone`, an IANA name (default
`Asia/Karachi`; MEVA site A uses `Etc/GMT+4`, which is UTC minus four hours because the IANA sign is
inverted). Naive recording start times in the site file and times parsed from file names are read in
that zone, never in the zone of the machine that runs, so a Kaggle machine in UTC and a laptop in
Pakistan produce the same timestamps. `Context.from_settings` sets the process zone, and every wall
clock reading (days, hours, clip labels, after hours rules, activity windows) goes through
`parallax.core.sitetime.local`. A store written before this rule holds timestamps read in the building
machine's zone and must be rebuilt from a fresh replay when that zone differed from the site's.

The web app shows footage times in the same zone. `GET /api/health` and `GET /api/sites` carry the
site's `timezone`; the app formats every footage time in it, reads the times typed into time filters
on the site's clock, groups by the site's calendar day, and shows the zone as a UTC offset beside the
footage clock. Times that are not footage times (when a bundle was imported) stay in the viewer's zone.

## Perception cache

A perception cache (`parallax/perception/cache.py`, built on a GPU with `build_cache`) is a pickle
`{meta, sessions}`. Each frame entry holds `camera_id`, `frame_idx`, `src_frame_idx` (the frame number in
the original recording), `ts` (recorder time), `shape`, `persons` and `objects` (observation dumps),
`embs` (one appearance vector per person, float16) and, when the cache was built with channels,
`channels: {name: {rows, vecs, boxes?, scores?}}`: the person rows a channel looked at on this frame,
their float16 vectors, and for `face` the face box in frame coordinates and its score. Channels look at
each track once per `every_s` seconds. `meta.channels` names each channel's model; `meta.proxies` maps
each recording name to its display proxy (`file`, `fps`, `frames`, `proxy_size`, `frame_size`). A proxy
holds only the sampled frames at the sampling rate, so frame k of the proxy is cache frame k of that
recording; the site file sets `frame_size` on the recording so decoded frames are in the cache's
coordinates. `CachedPerception` serves observations with the live frame's `ts` and `frame_idx` and keeps
the served entry in `cache.current_frame` for channel consumers.

Frame keys use the recorder's wall time on the site clock. `meta.timezone` records the zone the cache
was built in; a cache from before that field carries `meta.utc_offset_s` (the building machine's UTC
offset in seconds), and its keys are read with that offset so it still matches.

Playback sessions (`group_sessions`): recordings of one day with no gap longer than
`live.session_gap_s` play together; the clock jumps between sessions. The runtime and the cache builder
use the same grouping. Site calibration uses every session of the first recording days.

Gait memo (`reid.gait_memo`, `GaitMemo` in `parallax/modules/reid/gait.py`): an `.npz` of `keys`
(the first 24 hex digits of a SHA-1 over the resampled float32 keypoint sequence and the frame rate),
`vecs` (the gait vectors, float32) and `model` (the gait encoder name). A memo of another model is
ignored and logged as `gait_memo_ignored`. `scripts/kaggle_site_replay.py` writes it on a GPU together
with the site calibration; `live_stop` reports the memo's entries, hits and misses.

## Replay and determinism

`live.mode: replay` (the default) processes every sampled frame in order and runs agent cases on the
playback loop in footage order; `live.mode: realtime` is for live cameras, drops frames when behind
and runs cases on a worker thread. `live.seed` seeds every random generator and is logged in
`live_start`. With replay mode, the same footage, bundles and config give the same identities and
events; `parallax log digest` prints a hash of each (`parallax/live/digest.py`), which two runs must share.

Footage that is already in the store can be played again without changing it: Module 2 recognises a
tracklet whose boxes repeat a stored tracklet of the same camera at the same times and gives it the
stored id without storing it again; the anomaly module recognises an event id that is already stored
and does not flag, alert or investigate it again; an activity summary is rebuilt from the stored
tracklets and events of its window, and every window touched by a recording is rebuilt once more at
its end.
