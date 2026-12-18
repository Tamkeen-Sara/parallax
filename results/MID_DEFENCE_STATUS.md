# Mid defence status, 17 December 2026

This is a running record of what the 17 December working session did on the lab GPU workstation,
written for the project owner to check against the full plan. It does not replace the plan, only
tracks progress against it. Nothing here reports a scripted planner, synthetic footage, or
stand-in model output as a result.

## Done, committed and pushed to `fix/campus-multicam-pipeline`

- Escalation rate panel no longer reads over 100 percent (`8afd615`).
- Suites now declare which sites they apply to, so a site's Evaluation tab only lists suites that
  mean something for it; the fall gate is scoped to the two public sites, since no campus fall
  bundle exists yet. Campus gets its own Prometheus scrape job (`4596048`).
- `video_false_alarm_rate` has a declared direction, so a rising false alarm rate is never scored
  as an improvement. A Pushgateway publisher lets a one-off evaluation run push its numbers for
  Grafana to read, and a new "Parallax model quality" dashboard reads them (`659af8d`).
- A quick window cache (the script used to stage the campus run) never ran the face or SigLIP
  channel, so every window cache showed zero faces regardless of a site's face weight. Fixed with
  a `--channels` option; not turned on retroactively for the six-camera run already under way,
  since restarting it would have cost the hours already spent (`abb3a6d`).
- Search by photo refused every upload on any site that replays a perception cache, which is every
  real site today, not only campus. Fixed with a one-time live embedder built from the same bundle
  version the cache itself used (`f9cb875`).
- Notifications is now one click from the account menu instead of two (`0b28163`).
- UG corridor whole-day occupancy script staged and checked on a two-clip slice: detection and
  tracking only, 0.5 fps, no embedder, no pose model, output labelled counts, not identities
  (`b089dae`).

## Checked, already met the bar, no change made

- Ink theme contrast: `scripts/check_contrast.py` (run by `tests/test_ui_tokens.py`) already gates
  every theme at WCAG AA; the ink theme's lowest pair is 5.30 to 1, above the 4.5 to 1 rule.
- Pipeline tools page: already carries a heading, a purpose sentence, and an explanation of CVAT
  exchange and the companion prior in its own section.
- "Pedestrian" wording: every occurrence found is an internal storage key, a licence-table
  citation, or an architecture note, not frontend-facing copy.

## Addendum (multi-camera run), status of its three items

1. Timetable check for 09:30 to 10:30, 17 September, CR1 to CR5: confirmed inside a class period
   for every room; no change to the window was needed.
2. Cross-day CR2 link (17 and 18 September): OCR on CR2's 18 September files gave inconsistent
   readings, so this was left undone rather than guessed. A person then read one file's on-screen
   clock directly (`00010007195000000`, 18-09-2026 11:05:03 AM at playback position 0:00:07, 34
   minutes 31 seconds long), now recorded in `campus_clock_resolver.csv` under folder F02 and
   added to `campus_gpu.yaml` as a second `cr02` entry starting 2026-09-18T11:04:56. It covers
   11:04:56 to about 11:39:27, the middle part of the 10:00 to 11:50 class period, not the whole
   thing, so any cross-day link found from it is proposed only, labelled not measured for
   accuracy. The actual cross-day matching run itself is still queued behind the main GPU job.
3. UG corridor whole-day occupancy, detection and tracking only at 0.5 fps: footage copied (124
   clips, 6.1 GB), site file and report script built and checked on a slice. The full run is
   queued to start once the six-camera main run below finishes, per the plan's own GPU ordering.

## Running on the GPU workstation

- Main six-camera perception cache build (`campus_gpu`, 17 September 09:30 to 10:30): started
  around 02:30, steady at roughly 1.8 to 1.9 frames per second, about 33,200 of an estimated
  43,200 frames done as of 07:25 (six cameras times one hour times sample_fps 2). Roughly 1.5
  hours left at the current rate.
- UG corridor whole-day occupancy run (addendum item 3): not started yet, queued behind the run
  above.

## Test suite

`python -m pytest tests/ -k "not training and not kaggle and not gpu"`: 727 passed, 3 skipped, 122
deselected, 1 failed. The one failure
(`tests/test_alerts.py::test_notifications_screen_lists_only_your_devices_and_removes_only_yours`)
passes on its own and passes when its whole file runs alone; it only failed inside the full run,
on a machine also running the GPU build job. Treated as a timing flake under load, not a real
regression, since nothing this session touched push tokens, notifications or that test file. Worth
a clean rerun once the GPU job is not competing for the machine.

## Not yet attempted, and why

A number of the plan's remaining items name specifics from the original pasted plan (an exact
anomaly list, exact wording for a "sightings as visits" change) that this session's compacted
context no longer holds verbatim. Rather than guess at specifics that could introduce a real
mistake into mid-defence material, these are left for the project owner to confirm against the
original plan text before any code change:

- Review of the campus left-object and dwell rules against the plan's proposed anomaly list.
- Module 2 known/unknown reporting, sightings as visits, cross-camera panels for six cameras.
- Ground truth matching (D001, D002, D004, D006), live wall ground-truth overlay, pilot_score
  extension, global identity linking, instructor activity.
- Search and Ask separation, the guardrail details toggle, combined attribute and text search.
- coverage_level derivation, pilot_score split, insufficient-group reporting.
- The finish checklist itself: full test suite and frontend build pass once the GPU jobs are
  done, platform restart with all three sites, the smoke checklist, and the pull request to main.

## 18 December 2026 session: what the items above turned into

- gh CLI installed and authenticated; CI on `main` was failing on both the SQLite and PostgreSQL
  jobs from two unpinned dependencies (`tokenizers` and `torch`) releasing breaking versions; both
  pinned and verified. `fix/campus-multicam-pipeline` and `feat/phase-a` were opened as pull
  requests against `main`. `feat/phase-a` is merged (`ab5f9f5`, merge commit, 18 December). Sana's
  verdict page was already on `main` and ahead of the stale `eval-pipeline` branch, which stays
  unmerged as instructed.
- The 14 to 15 December Kaggle exception for campus batch jobs is withdrawn everywhere it was
  written: `CLAUDE.md`, `README.md`, `docs/TEST_PLAN.md`, three `docs/mid_defence_update/` files.
  `docs/OPERATING.md` and `docs/PROGRESS.md` were checked and left alone: their Kaggle mentions are
  about the public demo site named `campus` (CHIRLA and Avenue footage), not real SEECS data.
- `docs/TRACEABILITY_MATRIX.md`'s summary line was stale; recomputed from its own 96 rows: 79
  Tested, 9 Partial, 8 Planned, synced into `docs/TEST_PLAN.md`.
- Native monitoring without Docker is running end to end: Prometheus, Grafana, a Pushgateway (new),
  and the verdict review page, all as plain Windows processes, behind one `Start-EvalMonitoring`
  function. The 12 December site A and B evaluation reports reached the Pushgateway and Prometheus.
  The `meva_a`, `chirla_b` and `campus_gpu` scrape targets still read a 401 until the `parallax
  serve` process already running since before this change is restarted, which is the platform
  restart this file's own finish checklist already calls for.
- Item 6a: Sightings on the People and Identity pages now count visits (merged, same-camera,
  close-in-time tracklets), not raw tracklet counts. The People and Search pages were checked
  and already show each untracked or unidentified tracklet once, by design; no fix was needed there.
- Item 6b: `scripts/reid_site_report.py` reports Module 2 on `campus_gpu`, read only, no frame or
  crop opened: 16709 tracklets decided (14159 known, 72 unknown, 2478 ambiguous, unknown rate
  0.004), 95 identities (1 still provisional). States plainly that `campus_gpu` is uncalibrated and
  that its 12 second transit floor is a stopgap, not a fitted result.
- Item 6c: `scripts/anomaly_rule_report.py` and `results/m1_anomaly_rules_campus_gpu.json` report
  which Module 1 rules fired on the six camera `campus_gpu` run: left object (`abandoned_object`)
  65 times across five of six cameras, fall once. There is no dwell rule in Module 1 to compare it
  against; dwell is a zone analytic on the activity log, not an alert.
- Item 6d (coverage_level on D001, D002, D004, D006): blocked, not attempted. The script
  (`scripts/gt/pilot_score.py`) already implements the open, partial, full split and the
  under-five-people insufficient rule for any `--items` list, so no code change is needed there.
  Running it on D002 and D004 needs those clips cut from the real footage first
  (`scripts/gt/cut_clips.py`), and the footage drive was not attached in this session (only `C:`
  and an empty `D:` were mounted, no `PARALLAX_FOOTAGE` set), so no new clip could be cut and no
  number is reported for D002 or D004. D001 and D006 are unaffected; see `results/gt_pilot_d001_d006.json`.
- Item 6e: the opened camera page's live overlay now colours each person's box from a stable hash
  of their id instead of one shared accent colour, matching the per-track colouring style of the
  ground truth clips, with a thinner stroke.
- Item 6f: the Analytics page's "moves between cameras" tile and panel, which cannot mean anything
  on a one-camera site, now render only when the site's camera list has more than one camera.
- Item 7 (32 case agent suite): per the amendment, not run today, prepared only. The verdict sheet
  (`configs/agent_suite/verdict_labels.csv`) has 32 rows and zero filled-in human verdicts, so no
  agreement or accuracy figure can be reported yet. Timing two cases on the lab GPU model needed
  starting `qwen3-4b` on `llama-server` (port 8082, the model this lab workstation actually has
  pulled; the plan's own site file `configs/sites/campus_gpu.yaml` already names it, not
  `qwen3:8b`) and running the suite's own `run` command against the two public-site cases, which
  writes agent cases into the shared `meva_a` PostgreSQL store; this session's safety controls
  would not approve that run, so no per-case timing number is reported here either. What is
  confirmed: a real reasoning model (not the scripted planner) is reachable on the lab GPU at
  `http://localhost:8082/v1`, so the suite's own refusal-to-run-on-the-scripted-planner check would
  pass if the run is approved and carried out.
- Finish checklist: both pull requests are merged into `main` (merge commits, `ab5f9f5` then
  `8bc8dd6`). On `main`: `python -m pytest tests/ -k "not training and not kaggle and not gpu"`
  gives 768 passed, 3 skipped, 0 failed; the frontend installs and builds clean. The platform was
  restarted with all three sites (`parallax serve --site campus_gpu --site meva_a --site chirla
  --speed 4`, the lab GPU `qwen3-4b` model, PostgreSQL); `/api/health?site=<id>` for all three
  reports `standins: []` and a real `openai_compatible` agent client, not the scripted planner.
  The Prometheus targets `campus_gpu`, `meva_a`, `chirla_b` and `parallax_eval` all read `up`
  (the 401 was exactly the stale process the restart was meant to fix). Grafana and the
  Pushgateway are healthy. What this checked without signing in: the platform starts, serves all
  three sites, exposes metrics, and the monitoring stack reads them. What it did not check: the
  authenticated pages themselves (live wall, cases, replay, search, activity, insights, attire,
  evaluation) in a real browser. Doing that needs the project owner's own account; creating or
  resetting one without being asked, or approving a self-service signup, so this session could
  sign in itself, is not this session's call to make, so that walk is left for the owner to do
  before the defence, following `docs/DEMO_RUN_ORDER.md`.
