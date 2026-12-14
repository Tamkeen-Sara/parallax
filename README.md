# Parallax

An automated agentic platform for campus surveillance and person search. Final Year Project,
BS Data Science, NUST SEECS (2026 to 2027). Supervisor: Dr. Muhammad Moazam Fraz.
Co-supervisor: Muhammad Naseer Bajwa. Team: Tamkeen Sara, Sana Khan Khitran, Muhammad Furqan Raza.

Three analysis modules share one perception layer: anomaly detection (falls, fights, left
objects), long-term open-set person re-identification across cameras and days (appearance plus
gait), and natural-language person search. A three-tier cascade keeps cost low, and a reasoning
agent handles only uncertain cases and operator questions, citing verified evidence for every
sentence. Four pipelines (data, training, live, evaluation) connect only through versioned
artifacts and a shared store, and an annotation engine labels footage for every module.

## Rules the code enforces

- The campus footage folder is read only. Every tool refuses to write inside it, and the data
  tools snapshot the tree before and after a run and report any change.
- Nothing derived from campus footage leaves the lab. A site file declares `data_class: campus`
  (the default) or `public`; a campus site refuses every model host outside the lab network.
  Kaggle and Hugging Face are for public data only.
- No face recognition, no names, only pseudonymous ids. Faces are blurred in the interface.
- Every significant step is written to a hash-chained event log, so decisions replay exactly.

`CLAUDE.md` holds the full list of decisions and `docs/IMPLEMENTATION_PLAN.md` the task plan. New to the project?
Read `docs/PROJECT_GUIDE.md` first: it explains the problem, the solution, every component, what is built, what is left
and how it is deployed, from the beginning.

## Setup

Just cloned the repository? Follow `docs/SETUP.md`: `python scripts/setup_dev.py` does the whole setup, `python scripts/check_env.py`
shows what is ready, and `python scripts/run_demo.py` starts the demo. The manual steps are below.

You need Python 3.11 or newer, Node 22 and Git. FFmpeg is optional (ffprobe is used when
present; PyAV is the fallback). On Windows, run the commands in PowerShell from the repository
root.

```bash
python -m venv .venv
# Windows: .\.venv\Scripts\activate    Linux and macOS: source .venv/bin/activate
pip install -e ".[serve,dev]"            # add [train] to train, [perception] on the GPU workstation
cd frontend && npm install && npm run build && cd ..
cp .env.example .env                     # optional; see the comments inside
python -m pytest -q                      # CPU only, no network
cd frontend && npm test && cd ..         # keyboard-only review screen test
```

On the lab workstation, also:

- set `PARALLAX_FOOTAGE_ROOTS` to the campus footage folder, so every command refuses to write
  there, and deny write rights on that folder with `icacls`;
- run the reasoning model locally, for example `ollama serve` with `qwen3:8b` or vLLM, and set
  `agent.provider: openai_compatible` and `agent.base_url` in the site file;
- for Kaggle runs, save the API token in `~/.kaggle/` and set `PYTHONUTF8=1` on Windows.

Create accounts for the review screen and the admin pages (passwords come from an environment
variable, never the command line):

```bash
PARALLAX_NEW_PASSWORD='a long passphrase' parallax annotate add-user --pseudonym ann01 --roles annotator
PARALLAX_NEW_PASSWORD='another passphrase' parallax annotate add-user --pseudonym admin01 --roles admin
```

Roles are held per site: `parallax users approve op01 --roles operator --on meva_a` makes op01 an
operator of site `meva_a` only, and leaving out `--on` gives the roles on every site. The roles are
`viewer` (read only), `operator`, `annotator`, `adjudicator`, `site_admin` (everything on one site
except accounts) and `admin` (every site and the accounts). See `docs/CONTRACTS.md`, section 5.

## Quick start

```bash
parallax demo footage        # synthetic 3-camera, 2-day footage with ground truth (about 1.5 minutes)
parallax serve               # open http://localhost:8000
parallax demo run            # headless: every tier, evaluation and replay, with a printed summary
parallax campus run --video <path> --out <dir>   # a 7 to 60 minute campus video, resumable windows (add --plan-only first)
```

`parallax serve` calibrates Module 2 on the first recording day if needed, then replays the
footage as live cameras. The web app has a left rail with Live, Cases, Search, People, Activity
and Admin, and Review for annotators. The top bar holds the site, a camera filter, the theme
(parchment, midnight or ink) and the signed-in pseudonym. `docs/UI.md` describes the design
rules.

## Running the stores and servers

Every site has its own store (database, event log, evidence and accounts). Full details, including
setup, accounts, model servers and troubleshooting, are in `running instructions.txt`.

| Site file | Store | What it holds |
| --- | --- | --- |
| `configs/sites/campus.yaml` | `runs/campus` | Public datasets (CHIRLA and Avenue). Accounts admin01, ann01, op01, adj01. |
| `configs/sites/campus_real.yaml` | `runs/auto_campus_real_v3/work` | The real campus recording: labelling results, review pages and the live wall, all from one perception cache and one store. Local only, not in git. |

```bash
# the public datasets with the live wall, starting from an empty store (keeps accounts)
python -m parallax.cli.main serve --site configs/sites/campus.yaml --reset --speed 2 --port 8000
# the public datasets, stored results only (keeps data; the Live wall stays off)
python -m parallax.cli.main serve --site configs/sites/campus.yaml --no-live --port 8000
# the real campus recording: stored results and the live wall replaying the same footage
python -m parallax.cli.main serve --site configs/sites/campus_real.yaml --speed 1 --port 8001
# two sites from one server; the web app has a site picker, and the API takes ?site=<site id>
python -m parallax.cli.main serve --site configs/sites/demo.yaml --site configs/sites/chirla.yaml --port 8000
# local vision and reasoning models in Docker (CPU)
docker compose -f docker-compose.models.yml up -d vlm llm
```

The store is SQLite by default. For PostgreSQL with pgvector, install the driver
(`pip install -e '.[postgres]'`), start the database (`docker compose --profile postgres up -d
postgres`) and set `store.url: postgresql://parallax:parallax@localhost:5432/parallax` in the site file
or `PARALLAX__STORE__URL` in the environment. The store creates and migrates its tables itself with
Alembic; `parallax db current --site <site>` shows the schema revision and `parallax db upgrade`
applies it ahead of time. Several sites may point at the same database, since every row carries its
site. `make test-postgres` runs the whole test suite on PostgreSQL.

A server keeps its store across restarts: identities, their ids and the companion graph are reloaded, and
new people get the next unused id number. Playing a recording that is already in the store again is
recognised (same camera, same recorder times, same boxes): those people keep their stored ids and nothing is
stored twice; the same holds for events, alerts, cases and the activity log.

Recorded footage runs in `live.mode: replay` (the default): every frame is processed in order and agent
cases run in footage order, so two runs of the same footage, bundles and config give the same ids and
events. `parallax log digest --site <site>` prints a fingerprint of both to compare runs. Live cameras use
`live.mode: realtime`, which skips frames when processing falls behind. Pass `--reset` to wipe the store on start (accounts are kept), or
run `parallax reset --site <site>`, which asks for confirmation. `--no-live` skips the replay. Each separate server
uses its own sign in cookie, so two servers on one machine do not sign each other out.

Every row in the store carries the id of its site, and each site reads and writes only its own rows,
so sites may share one database. Sites served together by one server share the accounts of the first
site, and each account sees only the sites it holds a role on.

The real recording lives in `data/Footage`, which is read only and ignored by git. Build the
perception cache with `scripts/build_window_cache.py`, label it with `parallax annotate auto`, and
render an annotated video with `parallax annotate render-video`. Nothing derived from it leaves this
machine.

## What is real today

| Part | State |
|---|---|
| Module 2 appearance | CLIP-ReID recipe on CLIP ViT-B/16, trained on Kaggle: rank-1 0.940 and mAP 0.874 on Market-1501; promoted to production, tagged `research` |
| Module 2 gait | SkeletonGait trained on GREW, not fine tuned on campus data; in production, tagged `research` (OpenGait is academic use only) |
| Module 1 falls | Pose-window classifier trained on Le2i and UR Fall (`fall-pose-window-v3`); in production, tagged `research`. The aggression branch is not ported yet |
| Module 3 search | CLIP ViT-B/16 fine-tuned on RSTPReid (version 2): rank-1 0.576 on the test split against 0.137 zero-shot; in production, tagged `research` |
| Reasoning agent | The loop, evidence board, guardrails and replay are built. A local Qwen3 model through an OpenAI-compatible server is the real agent. Without one, a scripted planner runs and is labelled on every case; it is never reported as results. The first local model comparison was invalid (CPU timeouts) and needs the lab GPU |
| Annotation engine | Running on public CHIRLA pairs: Module 2 abstains on 17.8 percent and is right on 79.3 percent of the pairs it commits to (`results/annotation_engine.json`) |
| CVAT | Round trip verified against a real CVAT v2.82.0 on public footage, including a mouse edit, the MOT format and a 10 minute clip (`docs/CVAT.md`) |
| Timetable | Imported from the university workbook for CR1 to CR7 (122 weekly classes, 17 sections), linked to cameras, shown on the live wall |
| Sampling plan | `parallax data sample` chooses the windows of the two weeks that get manual ground truth, in three tiers, reproducibly |
| Section prior | Designed and approved, not built yet |
| Database | SQLite by default; PostgreSQL with pgvector works (`store.url: postgresql://...`) and the full suite passes on both |

All four production bundles carry the `research` licence tag, so a product build would refuse them.

Numbers on the synthetic demo footage are tests of the integrated system, not research results,
and numbers on public data are never reported as campus results. `CLAUDE.md` lists every
stand-in and how it is replaced.

## Working with campus footage

```bash
python scripts/footage/audit_footage.py "D:/footage" --out work/audit
python scripts/footage/inspect_bare_names.py "D:/footage" --out work/bare
parallax data resolve-bare-names work/bare/bare_names.csv --out work/resolver.csv
parallax data index "D:/footage" --out work/index --resolver work/resolver.csv
```

The index records each video's start time and where it came from, and applies the per-camera
clock offsets in `configs/sites/campus_clock_offsets.yaml`. Clips are references into the
original files; pixels are copied into the work area only when a stage needs them. See
`docs/REAL_FOOTAGE.md`.

## Annotation

Label tasks are YAML specs in `configs/annotation/tasks/`. Machines propose, a judge checks, and
people decide in the review screen; anomaly labels are never accepted automatically.

```bash
parallax annotate tasks                                      # list and validate the task specs
parallax annotate run --task identity_pair --records records.jsonl
parallax data queue --tasks identity_pair --size 200         # 40 / 30 / 20 / 10 sampling, 5 percent hidden gold
parallax annotate study --queue <queue id> --annotators ann01,ann02,ann03
```

Model proposers and judges run on Kaggle GPUs for public data (`annotate export-batch` and
`annotate kaggle-run`) and on the lab workstation for campus data. See `docs/ANNOTATION.md` and
`docs/LABELS.md`.

## Timetable, sampling and ground truth

The university timetable lives in a workbook that is kept out of git. Only the course code and subject columns are read,
so no teacher name enters the platform.

```bash
parallax data timetable-import --xlsx "data/Timetable/<workbook>.xlsx" --out configs/timetable/seecs_fall2026.csv
parallax data sample --index work/index --timetable configs/timetable/seecs_fall2026.csv     --rooms configs/timetable/seecs_rooms.csv --out work/ground_truth_plan.csv   # tiers A, B and C, seeded
```

A site file points at the two CSV files with a `timetable:` block (`timetable_file`, `rooms_file`, `timezone`). Templates are in
`configs/timetable/`. With a timetable, `/api/timetable` answers what is on now, what was on at a moment, and which cameras
and dated windows belong to a section, and the live wall shows the session on each tile with a filter by room kind and section.
The generated local files are ignored by git. Annotators follow `docs/ANNOTATION_GUIDELINES.md`, and box and track corrections
use CVAT with the menu in `configs/annotation/cvat/person_track.json`.

## How Kaggle training plugs in

Notebooks end with `export_bundle(...)`, which writes a validated `bundle.zip`. On the
workstation:

```bash
parallax train run --config configs/training/reid_clip.yaml --backend kaggle   # push, wait, pull, import
parallax bundle import bundle.zip --promote                                    # or import a downloaded zip
```

The gate runs the module's evaluation suites and promotes the bundle only if every gate suite
passes without regression. Every model, tool and dataset is listed with its licence in
`docs/LICENCES.md`, and `python scripts/check_licences.py` fails if a config names one that is
not. See `docs/TRAINING.md`.

## Repository map

```
parallax/core/          spine: schemas, store, hash-chained log, bundles, labels, footage guard, licences, timetable
parallax/perception/    video feeds, RF-DETR and fallback detectors, ByteTrack, RTMPose
parallax/modules/       Module 1 anomaly, Module 2 reid, Module 3 search
parallax/live/          live runtime (three tiers) and the activity log
parallax/orchestrator/  reasoning agent, evidence board, model clients, guardrails, replay
parallax/pipelines/     data (footage index, reference clips), annotation, training, evaluation
parallax/api/           FastAPI REST and WebSocket, sign in, annotation review endpoints
frontend/               React, TypeScript and Vite web app (theme in src/theme)
configs/                sites, annotation tasks, label mappings, suites, data manifests, training, timetable templates
scripts/                footage audit, annotation runs, licence and contrast checks
notebooks/kaggle/       training notebooks and export cells
docs/                   plan, contracts, labels, annotation, UI, licences, operating guide
```

## Documentation

- `docs/PROJECT_GUIDE.md`: the complete guide to the project, written for a newcomer.
- `docs/PROGRESS.md`: what is built, what is waiting and what is parked.
- `CLAUDE.md`: rules, decisions, architecture map, stand-ins, next work.
- `docs/IMPLEMENTATION_PLAN.md`: phases and tasks with their acceptance tests.
- `docs/OPERATING.md`: runbook for running, importing models and retraining.
- `docs/CONTRACTS.md`: interfaces between parts, the bundle contract, the API, time.
- `docs/LABELS.md`, `docs/ANNOTATION.md`: the label schema and the annotation engine.
- `docs/ANNOTATION_GUIDELINES.md`, `docs/CVAT.md`: the instruction sheet for annotators and the CVAT round trip.
- `docs/UI.md`: the design system and the review screen.
- `docs/LICENCES.md`: the licence register.
- `docs/MODULE2.md`, `docs/TRAINING.md`, `docs/DATA.md`, `docs/EVALUATION.md`, `docs/REAL_FOOTAGE.md`.

## Licence

Code under Apache-2.0. Public datasets are used under their own terms and are never committed.
Footage of real people from either institution never enters this repository.
