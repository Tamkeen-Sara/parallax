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

## Annotation

| File | What it holds | Produced by |
| --- | --- | --- |
| `annotation_engine.json` | Proposer and judge accuracy per label type against public ground truth; shown in full on Label, Pipeline quality | The annotation engine's evaluation runs; simulated reviews are marked as such inside the file |

## Still to come

- M1 on site A: the face channel table on the MEVID cameras of site A needs per clip identity truth,
  which MEVID does not give (`docs/mvp/BLOCKERS.md`, D1); site B is in
  `m1_face_channel_chirla_b.json`.
- M3 attribute retrieval on site A, which needs attribute labels that site A does not have.
- P4, the retraining loop on site A: 150 identity pairs wait for a person's review in the app;
  `scripts/p4_site_a_loop.py finish` then writes `p4_retraining_loop_meva_a.json`.
- A1 asks for one command per site, `parallax eval run --site <site file> --all`, that writes every
  table. The command exists; making each table above come out of it, with its run id recorded in the
  file, is still open.

A new table is added as one JSON file with `title`, `module`, `description`, `source` (the run that
produced it), `tables` (each with `columns` and `rows`) and `notes`, and gets a row here in the same
commit.

## Evaluation runs per site

Written by `parallax eval run --site <id>` on each site of `configs/sites/index.yaml`. A suite
without its data or bundle on this machine is listed as not scored, with the reason.

| File | Site | Run id | Code commit | Suites scored |
| --- | --- | --- | --- | --- |
| `eval_chirla_b.json` | chirla_b | `20261212T141630Z-5d9d6c` | `8c80483` | 8 of 9 |
| `eval_meva_a.json` | meva_a | `20261212T165204Z-655cfe` | `8c80483` | 9 of 9 |
