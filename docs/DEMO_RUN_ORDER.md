# Mid defence run order, 18 December 2026

Exact commands and click path for the mid defence demonstration on the lab GPU workstation, all
three sites together (`campus_gpu`, `meva_a`, `chirla`), with a fallback for every risky step. This
complements `docs/DEMO_SCRIPT.md`, which is the site A walkthrough on its own; use this document
for the order of commands and what to do if a step does not come up in time.

## Before the audience arrives

1. Open PowerShell and load the lab kit, once:
   ```powershell
   Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass -Force
   . C:\Users\domain1\transfer_kit\lab_kit\lab_env.ps1
   ```
2. Start PostgreSQL if it is not already running: `Start-Database`.
3. Start the reasoning models: `Start-Qwen`. This starts `qwen3-4b` on port 8082 (the text agent) and
   `qwen3-vl-2b` on port 8081 (its eyes), both on the lab GPU. Wait for "Model on port 8082 is ready."
   and the same for 8081; each can take a minute or two to load.
4. Start the platform with all three sites: `Start-Parallax -Site campus_gpu, meva_a, chirla`.
   Leave this window open; it prints the server's log. Open http://localhost:8000 in a browser once
   it prints that it is listening.
5. Start monitoring: `Start-EvalMonitoring`. It prints four URLs: Prometheus, Grafana, the
   Pushgateway and the verdict review page. Open the Grafana one and confirm the "Parallax model
   quality" dashboard loads.
6. Sign in once as each account you will show (administrator, operator, viewer) in its own browser
   profile, so nobody has to sign in and out during the demonstration.

**Fallback if a step above does not come up in time:** show the site that is ready and say which is
not; do not wait for it live. `campus_gpu` is the site under most risk, since it is the newest and
largest perception cache; `meva_a` and `chirla` are smaller public sites and should come up first.

## Click path

### 1. Live wall and identities (`campus_gpu`)

1. Switch the site selector to `campus_gpu`. Monitor, Live: the six camera wall. Point out that each
   known person's box is now its own colour, the way the ground truth clips are annotated.
2. Click a camera's tile to open it full screen; hover a box to show its attributes.
   **Fallback:** if the live feed has not reached a camera with people in frame yet, open a
   different camera's tile, or fall back to `meva_a`'s single camera, which is always populated.
3. Investigate, People: open an identity, point at "Sightings" (now visits, not raw tracklet
   fragments) and its trajectory across cameras.
   **Fallback:** if `campus_gpu` shows no identities yet (the cache still indexing), switch to
   `meva_a` or `chirla_b` for this step; both already have identities from earlier runs.

### 2. Alerts and cases

1. Monitor, Alerts: the alert centre. Acknowledge one alert and resolve it with a note.
2. Investigate, Cases: open a case; point out that every sentence cites verified evidence and the
   case can be replayed from the log.
   **Fallback:** if `campus_gpu` has not raised a case yet, this is expected: its agent suite has
   not run today (see `results/MID_DEFENCE_STATUS.md`). Use a `meva_a` or `chirla_b` case instead.

### 3. Search and replay

1. Investigate, Search: a text description, then search by photo.
2. People, an identity, Replay: the path across cameras on the 3D replay view.
   **Fallback:** if the 3D scene does not load (it is the one WebGL-dependent page left in the
   build), describe the path from the identity page's own camera timeline instead; that page needs
   no 3D.

### 4. Insights

1. Insights, Analytics, `campus_gpu`: occupancy, the moves-between-cameras panel (six cameras, so it
   shows), dwell and camera health. Say: the panel and its tile now hide themselves on a site with
   only one camera, fixed today, since a move from one camera to another cannot exist there; both
   sites shown in this demo have several cameras, so this is described rather than shown live.
2. Insights, Attire (administrator): the concealment analysis for `campus_gpu`, coverage_level
   split where it exists.
   **Fallback:** if a coverage level is marked insufficient (fewer than five people), say that the
   bar is five people and move on; do not read a rate off an insufficient group.

### 5. Evaluation and monitoring

1. Admin, Models and Results: the component reproductions against the paper's numbers.
2. Open the Grafana URL from `Start-EvalMonitoring`: "Parallax model quality" dashboard, both public
   site reports side by side.
   **Fallback:** if a panel is blank, say the Pushgateway publish for that suite has not run since
   the restart, and show the same numbers from `results/*.json` directly instead.
3. Admin, System: the event log integrity check and per-stage latency.

## If something breaks

Say what it is and move on; do not fix it live. Note it in `results/MID_DEFENCE_STATUS.md`
afterwards. The three sites are independent in the store (kept apart by site id), so a problem on
one site is never a reason to avoid showing another.
