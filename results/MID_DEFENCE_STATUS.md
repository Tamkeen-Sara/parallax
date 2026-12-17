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
