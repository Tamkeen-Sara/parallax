# Demo script: Phase A on MEVA site A

Run time about 30 minutes. The demo walks through the five areas on site A (public MEVA footage),
restarts the server halfway to show that identities survive a restart, and raises one alert of each
kind. Every number shown on screen comes from real models on public data; say so when asked, and
say which parts are still stand-ins when the banner names them.

## Before the meeting (30 minutes ahead)

1. Start the services site A needs: PostgreSQL (`docker compose --profile postgres up -d`) and the
   local reasoning model (`docker start parallax-ollama-1`, Qwen3-1.7B on the laptop CPU; on the lab
   workstation use Qwen3-8B).
2. Start the server with site A first and the demo classes site second:
   `parallax serve --site configs/sites/meva_a.yaml --site configs/sites/demo_classes.yaml --port 8000`
   Do not pass `--reset`: the store keeps every identity from earlier runs.
3. Sign in once as each demo account (administrator, operator, viewer, annotator) in its own browser
   profile, so nobody signs in and out during the demo. Passwords come from the
   `PARALLAX_NEW_PASSWORD` environment variable when the accounts are made and are never written down
   in the repository.
4. Open Admin, Data and jobs and check that the recordings and the perception cache are found. If
   anything is missing, start with the stored records only and skip the live wall.
5. Write down one identity id from Investigate, People (for example P3) and its number of sightings.
   It is checked again after the restart.

## Part 1. Monitor (6 minutes, operator)

1. Landing page: the site in 3D with live tracks. Say: one platform, five areas, roles per site.
2. Monitor, Live: the camera wall. Say: Tier 1 runs on every frame; uncertain cases go to a second
   look and only then to the reasoning agent.
3. Monitor, Site in 3D: click a camera to fly to it and open its feed.
4. Monitor, Alerts: the alert centre with the lifecycle. Acknowledge one alert and resolve it with a
   note. Say: every step is in the tamper-evident log with who did it.

## Part 2. Investigate (8 minutes, operator)

1. Events: filter by kind and camera, open one event.
2. Cases: open a case. Say: every sentence cites verified evidence; a sentence without evidence is
   removed by a guardrail in code, and the case can be replayed exactly from the log.
3. Ask: ask "where did P3 go?". The answer comes from the local Qwen3 model (it takes a few minutes
   on the laptop CPU) and offers "Replay the path of P3".
4. People, then the identity, then Replay: the path across cameras on the 3D site. Say what the
   pictures are: cut from the full size recordings.
5. Search: a text description, then search by photo with faces hidden. Watchlist: add the identity
   with a reason and an expiry. Say: attire is a search attribute, never an alert rule, and the
   server refuses a rule or a reason that mentions it.

## Part 3. Restart (3 minutes)

1. Stop the server (Ctrl+C) and start it again with the same command as above.
2. Open the identity noted before the meeting. Say: the id and every sighting are the same, because
   identities are stored, not rebuilt; footage replayed after a restart is recognised as already
   seen and keeps its ids.

## Part 4. Alerts of every kind (4 minutes, administrator)

1. Admin, Alert rules: the rules of the site in plain sentences. Turn on a movement rule and add an
   analytics rule (occupancy above 10) if the site has none.
2. Under "Test the rules", press each of the five buttons: anomaly, identity, movement, analytics and
   health. Each says which rule fired; the alerts appear at once on the operator's screen and in the
   alert centre. Say: the signal is scripted and logged as a test; the rule, the engine, the delivery
   and the lifecycle are the real ones.
3. Phone push: show Profile, Notifications. Push reaches a phone only when a Firebase project is
   configured for the site; until then the page says so, and this step is skipped. On a campus site a
   push carries only a fixed message and the alert id.

## Part 5. Insights and Label (4 minutes)

1. Insights, Analytics: occupancy, flows, dwell and camera health on site A.
2. Switch the site to the demo classes site. Insights, Classes. Say: these records are invented to
   show the screen; every page says so, and nothing on that site is a result.
3. Label, Releases and Pipeline quality (administrator): frozen label releases and the proposer and
   judge accuracy per label type. Label, Review (annotator): do two items with the keyboard.

## Part 6. Admin (5 minutes, administrator)

1. Sites: the cameras, models and the identity calibration actually loaded.
2. Data and jobs: the recordings, the cache, what the store holds and every Kaggle run.
3. Models and Results: the component reproductions beside the paper's numbers, with the notes that
   limit them.
4. Audit log: the acknowledgement, the watchlist change and the test signals from earlier, with who
   did each.
5. System: throughput, latency per stage and the event log integrity check.

## If something breaks

Say what it is and move on; do not fix it live. Note it for the list of things the demo taught us.
