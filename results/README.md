# Results

Every results table of the project is one JSON file in this folder. The web app shows all of them
on Admin, Results (`/admin/results`), with the notes that limit how each table may be read. This
file lists each table with the run that produced it, so any number can be traced back to its run.

Every number here comes from a real model run on public data. Numbers from the scripted planner,
the synthetic demo footage or a stand-in model are never recorded as results (rule 6 of
`CLAUDE.md`). A file's `notes` say what its numbers do not show, for example a model that was
trained on the same site it is scored on.

## Component reproductions (Phase A, C tasks)

| File | What it holds | Produced by |
| --- | --- | --- |
| `components.json` | Each component on the paper's own benchmark, with the paper's number, ours and the gap: C1 CLIP-ReID on Market-1501, C2 clothing change on Celeb-reID and MEVID (cross dataset), C4 face verification on LFW, C6 text search on RSTPReid, C7 video anomalies on Avenue (authors' pipeline and the open licence reimplementation), C8 falls on the OmniFall Le2i cross view test | One row per run; the `Run id`, `Bundle version` and `Code commit` columns name it (for example C1 `train-20261209-192957-9f17d2`, C6 `kaggle tamkeensara/parallax-m3-search-v2`) |
| `c5_gait_keypoint_gap.json` | C5: the published SkeletonGait checkpoint fed with HRNet and with RTMPose keypoints on CHIRLA | Kaggle kernel `tamkeensara/c5-keypoint-gap-chirla`, code commit `47199fa` |

## Modules

| File | What it holds | Produced by |
| --- | --- | --- |
| `m2_anomaly_meva_a.json` | M2: the anomaly cascade on site A per camera hour, each object flag against labelled object activities, and the C7 and C8 benchmarks | `scripts/m2_site_a_anomaly.py` on the site A replay `sanakhitran/site-replay-meva-a-agent` (code commit `d9c2cf5`), 11 December 2026 |
| `module1_fall.json` | Module 1: fall models on held out Le2i Home rooms | `scripts/module1/compare_fall_bundles.py`, output `runs/module1/compare_fall.json` |
| `module2_campus.json` | Module 2: identity metrics on the three day public site `campus` (CHIRLA and CUHK Avenue) | `scripts/module2/reid_lab.py` runs of 7 October 2026 |
| `reid_min_known_frames_chirla.json` | Module 2: a minimum of frames before a person is called known, on the same site | `scripts/module2/reid_lab.py run` on `runs/perception_cache/trained/campus_cache.pkl`, 10 December 2026 |
| `reid_wrong_id_sweep_chirla.json` | Module 2: calibration cost of a wrong id, clean crop overlap, consolidation and provisional merging, one change per row, with merged and split shares | Kaggle kernel `tamkeensara/reid-sweep-chirla` (`scripts/kaggle_reid_sweep.py`), 11 December 2026 |
| `m1_face_channel_chirla_b.json` | M1: the face channel's weight on site B, against merged and split identities | Kaggle kernel `tamkeensara/reid-sweep-chirla-b`, code commit `44bfb52`, 11 December 2026 |
| `analytics_meva_a.json` | P2: occupancy on site A against the MEVA lower bound (most labelled people at one moment); activity counts beside the labels, unscored | `scripts/p2_analytics_truth.py --site meva_a`, 11 December 2026 |
| `trajectory_meva_a.json` | P3: ground path error against the MEVA GPS loggers, with a shifted clock control, and transition time error on the 3 moves of the second day | `parallax spatial evaluate --site meva_a`, 12 December 2026, with both days of site A in the store |
| `module3_search.json` | Module 3: text to person search on RSTPReid | Kaggle output of `parallax-m3-search`, file `m3_metrics.json` |
| `module3_image_search.json` | Module 3: search by photo on CHIRLA tracklets | `scripts/module3/eval_image_search.py` |

## Agent

| File | What it holds | Produced by |
| --- | --- | --- |
| `agent_meva_a.json` | C10: the local reasoning model (Qwen3-8B) on MEVA site A cases, two runs: soundness, abstention, replay, verdict agreement | Kaggle kernels `tamkeensara/site-replay-meva-a-agent` (commit `42569b0`) and `sanakhitran/site-replay-meva-a-agent` (commit `d9c2cf5`) |
| `agent_chirla_b.json` | C10: the local reasoning model (Qwen3-8B) on CHIRLA site B cases, one run: soundness, abstention, replay | Kaggle kernel `sanakhitran/site-replay-chirla-b-agent` (commit `164a27e`) |
| `agent_campus.json` | The agent and an end to end run on the public demo site `campus` | `runs/campus_check/report.json` |

## Ground truth pilot

| File | What it holds | Produced by |
| --- | --- | --- |
| `gt_pilot_d001_d006.json` | The pipeline against the first two SEECS ground truth clips (D001 and D006, 30 seconds each, 91 people): detection precision and recall by visibility and by row, identity within the clip (IDF1, switches, fragments), recall by derived coverage level (open, partial; the full level has one person and is reported as insufficient), and attribute agreement per person | `scripts/gt/pilot_score.py` on the lab laptop, 16 December 2026; campus perception, 5 frames a second, no pose |

## Annotation

| File | What it holds | Produced by |
| --- | --- | --- |
| `annotation_engine.json` | Proposer and judge accuracy per label type against public ground truth; shown in full on Label, Pipeline quality. The identity pair judge (InternVL3.5-4B, independent answers) was run again on 600 public CHIRLA pairs on 16 December 2026: agreement 0.617 and false accept rate 0.585 on the 461 pairs with gold, against 0.725 and 0.476 on 10 November. The pair builder has put consecutive chunks of one tracker id first since 11 November, so the two pair sets share only 52 gold pairs, on which the judge gave the same label 50 times. The earlier run is kept under `previous_runs` | The annotation engine's evaluation runs; the judge rerun is Kaggle kernel `sanakhitran/parallax-annotate` with `scripts/annotation/kaggle_identity_judge.py`; simulated reviews are marked as such inside the file |
| `p4_retraining_loop_meva_a.json` | P4 and M1 on site A: Module 2's same or different decision on 150 reviewed identity pairs, 79 of them called same or different, before and after a held out refit of its two thresholds, the held out curve of wrong identities against abstentions over ten costs of a wrong identity, and the refit thresholds now applied to site A; also how often Module 2's person ids agree with the reviewer | `scripts/p4_site_a_loop.py finish`, study `s-p4-site-a-1797016880625`, label release `lrel-7bc7ec3fed5b52a1`, one reviewer (adm01), 15 December 2026 |

## Web app

| File | What it holds | Produced by |
| --- | --- | --- |
| `ui_audit_meva_a.json` | A0: every page opened as every role on site A, 0 findings | `scripts/ui_audit.py --site meva_a --results`, 13 December 2026 |
| `ui_audit_chirla_b.json` | A0: the same on site B, 0 findings | `scripts/ui_audit.py --site chirla_b --results`, 13 December 2026 |
| `frontend_perf.json` | U2a: loading order and 3D frame rate on the development laptop; loading meets the target, 3D runs at 13 to 30 frames per second against a target of 50 | `scripts/frontend_perf.py --site meva_a`, 11 December 2026 |

## Celeb-reID suite: a model result, not a protocol bug

The `reid-retrieval-celebreid` suite fails with Rank-1 0.519 and mAP 0.080 for the production
appearance model (2026.11.10-181557). This was checked on 16 December 2026 by scoring both appearance
bundles with the suite's own code on the same official split (2,972 queries, 11,006 gallery images):

| Bundle | Trained on Celeb-reID | Rank-1 | mAP | True matches in the top 10, mean |
|---|---|---|---|---|
| 2026.11.10-181557 (production) | no | 0.519 | 0.080 | 1.86 |
| 2026.10.07-061608 (clothing change) | yes | 0.658 | 0.280 | 4.20 |

The suite reproduces the clothing change bundle's own training record (Rank-1 0.657, mAP 0.280), so the
evaluation is correct. The protocol was checked as well: no query identity is missing from the gallery,
the same camera rule removes nothing (Celeb-reID has no camera labels), and only 8 query images also
appear in the gallery. Each query has a median of 38 true matches, most of them in other clothes, so a
model that finds one same outfit image first scores Rank-1 while its mAP stays low. The production model
never saw Celeb-reID in training, and published clothing change results on this split are of the same
order (Rank-1 51.2, mAP 9.8 for the paper C2 compares with). The suite stays failing honestly.

## Scope of the site A measures

By the decision of 13 December 2026 (`docs/mvp/BLOCKERS.md`), M1's face channel is measured on site B
(`m1_face_channel_chirla_b.json`) and on MEVID's protocol (`components.json`, C2). Site A reports only
the wrong identity rate on the P4 reviewed pairs (`p4_retraining_loop_meva_a.json`).

M3's attribute measure is the PA-100K suite, by the same decision. No attribute score is claimed for site A.

P3's transition time error on site A is reported with its count: 3 held out moves, none confirmed by GPS,
so it is not read as accuracy. The travel time prior stays off in Module 2 (decision of 15 December 2026).

Module 2 on site A uses the accept and reject thresholds refitted on the P4 review
(`configs/calibration/meva_a_reid_p4.json`, decision of 15 December 2026). The P4 file reports the whole
trade-off, not one number: on 79 held out pairs the chosen point gives 7.6% wrong identities with 46.8%
abstention, and the curve shows what a lower or higher cost of a wrong identity would give instead.

A new table is added as one JSON file with `title`, `module`, `description`, `source` (the run that
produced it), `tables` (each with `columns` and `rows`) and `notes`. In the same commit it gets a row
here and an entry in `configs/results.yaml`, which names its run.

## Evaluation runs per site

Written by `parallax eval run --site <id>` on each site of `configs/sites/index.yaml`. A suite
without its data or bundle on this machine is listed as not scored, with the reason.

| File | Site | Run id | Code commit | Suites scored |
| --- | --- | --- | --- | --- |
| `eval_chirla_b.json` | chirla_b | `20261212T141630Z-5d9d6c` | `8c80483` | 8 of 9 |
| `eval_meva_a.json` | meva_a | `20261212T165204Z-655cfe` | `8c80483` | 9 of 9 |

## Run id of every table

Written by `parallax eval run --site <id> --all` from `configs/results.yaml`. A table this machine
can produce carries the id of the evaluation run that last wrote it. A table from a Kaggle run keeps
that run's id. Where a run id was never recorded, the row says so.

| File | Site | Run id | Code commit |
| --- | --- | --- | --- |
| `agent_campus.json` | none | not recorded; local run, output runs/campus_check/report.json | 6844e14 (commit that recorded the file) |
| `agent_chirla_b.json` | chirla_b | kaggle sanakhitran/site-replay-chirla-b-agent | 164a27e |
| `agent_meva_a.json` | meva_a | kaggle tamkeensara/site-replay-meva-a-agent and sanakhitran/site-replay-meva-a-agent | 42569b0 and d9c2cf5 |
| `analytics_meva_a.json` | meva_a | 20261213T141630Z-tables-963cf2 | 31ce24c |
| `annotation_engine.json` | none | not recorded per task; scripts in scripts/annotation | b46a412 (commit that recorded the file) |
| `c5_gait_keypoint_gap.json` | none | kaggle tamkeensara/c5-keypoint-gap-chirla | 47199fa |
| `components.json` | none | one per row, in the Run id column | one per row |
| `m1_face_channel_chirla_b.json` | chirla_b | kaggle tamkeensara/reid-sweep-chirla-b | 44bfb52 |
| `m2_anomaly_meva_a.json` | meva_a | 20261213T141630Z-tables-963cf2 | 31ce24c |
| `module1_fall.json` | none | not recorded; local run of scripts/module1/compare_fall_bundles.py | 6844e14 (commit that recorded the file) |
| `module2_campus.json` | none | not recorded; local runs of scripts/module2/reid_lab.py, 7 October 2026 | 6844e14 (commit that recorded the file) |
| `module3_image_search.json` | none | not recorded; local run of scripts/module3/eval_image_search.py | 236a3f4 (commit that recorded the file) |
| `module3_search.json` | none | kaggle parallax-m3-search | 6844e14 (commit that recorded the file) |
| `reid_min_known_frames_chirla.json` | none | not recorded; local run of scripts/module2/reid_lab.py, 10 December 2026 | 843bd71 (commit that recorded the file) |
| `reid_wrong_id_sweep_chirla.json` | none | kaggle tamkeensara/reid-sweep-chirla | 44bfb52 (commit that recorded the file) |
| `trajectory_meva_a.json` | meva_a | 20261213T141630Z-tables-963cf2 | 31ce24c |
| `ui_audit_chirla_b.json` | chirla_b | audit-20261213T145223Z | 3f5890f |
| `ui_audit_meva_a.json` | meva_a | audit-20261213T144036Z | 3f5890f |
