# Progress

This file tracks the implementation plan (`docs/IMPLEMENTATION_PLAN.md`) against what exists in the code. It says
which tasks are built and tested, which are built but not yet run on real data or real servers, and which are
not started. Update it in the same commit as the work. Last updated 13 November 2026.

## Built and tested (CPU, no network)

| Task | What exists |
| --- | --- |
| 0.1 to 0.6 | Corrected docs, label schema 0.1 and 0.2, read only footage index, reference clips, clock offsets, licence register |
| 1.6, 1.7, 1.8 | Simulated annotator, annotation engine (proposers, judges, routing), judge protocol |
| 1.11, 1.12 | Live replay of a held out public split, live labelling workflow |
| 1.13 | `parallax campus run`: windows, resume file, disk check, footage guard, measured time estimate, timing table |
| 2.1, 2.2, 2.3 | Pre-screen, review queue sampler with hidden gold, annotation study service and review screen |
| 2.5, 2.6, 2.7 | Nightly scheduler and retention, licence tags and the product build, search by photo |
| 2.10, 2.11, 2.12 | Module 2 repair, companion prior, concealing garment tag |
| 2.13 | Simple review screen |
| 2.14 | Strict real models mode (`strict_models`, `allow_standins`), reported by `/api/health` and a banner in the web app |
| Extra | Pipeline tools page, per site session cookie, looped live replay, stored evidence clip on the live wall, vision re-rank for text search (`search.vlm_rerank`) |

## Built, not yet run for real

| Item | What is missing |
| --- | --- |
| 1.10 CVAT | Tested against a mock server only. A real server needs the image pull of about 4 to 5 GB (`docker-compose.cvat.yml`, `docs/CVAT.md`) |
| Vision labelling on campus data | Runs on the CPU with Qwen3-VL-2B. The coverage level and outer layer tasks were skipped in the first run |
| Model judge on campus data | Measured on identity pairs only, on Kaggle (agreement 0.72, false accept 0.48), so auto accept stays off |
| Vision re-rank of search | Tested with a stub server; not measured against operator queries yet |

## Not started or waiting on a decision

| Item | Note |
| --- | --- |
| 1.1 to 1.5 on real bundles | Appearance and gait bundles are promoted. Module 1 bundles (Sana) and the Module 3 text to person bundle (Furqan) are not |
| 1.9, 1.14 | Rehearsal datasets and proposer fine tuning on Kaggle |
| 2.4 | PostgreSQL with pgvector (SQLite is the development default) |
| 2.8, 2.9 | New evaluation suites, coverage view |
| 3.1 to 3.3, phase 4 | Swap test, readiness report, one command evaluation, the campus run |

## Parked work, in order

1. Re-embed the public CHIRLA cache with the clean appearance bundle (Kaggle, public data only).
2. Rebuild the real campus cache with pose on (RTMPose), then rerun labelling.
3. Module 3 training of a stronger text to person matcher (Kaggle, Furqan).
4. Aggression detector (low priority).
5. A real CVAT round trip.
