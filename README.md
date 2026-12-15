# Parallax

An automated agentic platform for campus surveillance and person search. Final Year Project,
BS Data Science, NUST SEECS (September 2026 to May 2027), built in the MachVis lab. Supervisor:
Dr. Muhammad Moazam Fraz. Co-supervisor: Muhammad Naseer Bajwa. Team: Tamkeen Sara, Sana Khan
Khitran, Muhammad Furqan Raza.

Three analysis modules share one perception layer (RF-DETR detection, RTMPose keypoints, ByteTrack
tracking, SigLIP 2 embeddings, run once per frame):

- Module 1, anomaly detection: falls, fights and open-set discovery of unusual activity.
- Module 2, long-term open-set re-identification across non-overlapping cameras and days:
  appearance, gait and a face channel, with abstention when the evidence is weak. Identities are
  pseudonymous (P17).
- Module 3, person search by text, by photo and by attributes, with reports.

A three-tier cascade keeps cost low: Tier 1 runs on every frame, Tier 2 takes a specialist second
look at flagged clips only, and Tier 3, a reasoning agent run locally (Qwen3), handles only
uncertain cases and operator questions, citing verified evidence for every sentence. Four pipelines
(data, training, live, evaluation) connect only through versioned bundles and a shared store, and
every significant step is written to a hash-chained log, so every decision can be replayed exactly.

## Project status (16 December 2026)

Phase A (from 7 December 2026, `docs/mvp/PHASE_A_SPEC.md`) is in its last week before the mid
defense on 18 December 2026, which is the FYP-I demonstration. The platform runs end to end on two
public sites (MEVA site A and CHIRLA site B) and on recorded SEECS footage in the lab.

Models in production (`parallax bundle list`):

| Component | Bundle | What it is |
| --- | --- | --- |
| Module 2 appearance | `reid/appearance` 2026.11.10-181557 | CLIP-ReID recipe on CLIP ViT-B/16, tuned for surveillance (Market-1501 rank-1 0.940, mAP 0.874) |
| Module 2 gait | `reid/gait` 2026.11.11-053253 | SkeletonGait trained on GREW, academic licence |
| Module 1 falls | `anomaly/fall` 2026.10.06-214550 | Pose-window fall classifier (`fall-pose-window-v3`) on Le2i and UR Fall |
| Module 3 text search | `search/text_image` 2026.11.13-184443 | CLIP ViT-B/16 fine-tuned on RSTPReid (rank-1 0.576 against 0.137 zero-shot) |
| Module 3 attributes | `search/attributes` 2026.12.11-140328 | PA-100K ResNet-50 attribute model |

What is measured, with the run behind every number, is in `results/` and on the Results page of
the web app (Admin, Results). Some points to read the tables by:

- Module 2 reports two appearance models side by side: the surveillance-tuned model in production
  and the clothing-change model (2026.10.07-061608, Celeb-reID rank-1 0.66, mAP 0.28). The
  production model fails the Celeb-reID gate (mAP 0.080), which is a trade-off, not a protocol bug.
- On site B the face channel cut merged identities from 0.26 to 0.02 and raised IDF1 from 0.57 to 0.60.
- On site A, Module 2 uses thresholds refitted on 150 reviewed identity pairs. On 79 held out
  pairs the chosen point gives 7.6 percent wrong identities with 46.8 percent abstention, and the
  whole trade-off curve is reported, not just this one point.
- The local reasoning model (Qwen3-8B) has been run on the cases of both public sites. Replay on
  site A waits for a rerun on a fresh log. The archived log is kept as a test of break detection.
- The Avenue video anomaly gate (0.786) fails and is reported as failing.

In progress or waiting:

- The SEECS ground truth. Clips D001 and D006 are annotated, and a pilot scorer compares the
  pipeline with them (`scripts/gt/pilot_score.py`). Release v1 is frozen in January 2027.
- The agent case suite of 30 or more cases, with four runs (normal, no abstention, no evidence
  board, replay) on the lab GPU and verdict labels from two people.
- V-JEPA 2 normality per campus camera and the held-out room gap (`scripts/jepa/vjepa_campus.py`,
  lab GPU).
- Browser push for alerts through Firebase (built; acceptance on a real browser pending).
- Monitoring with Prometheus and Grafana (built; first run on the lab machine pending).
- After the mid defense: the second institution, labelled with the annotation pipeline and used as
  the generalisation test set.

`docs/PROGRESS.md` tracks every task, `docs/mvp/BLOCKERS.md` the open blockers and deviations, and
`worklog.md` what was done, in order.

## Rules the code enforces

- The campus footage folder is read only and is the only copy. Every tool refuses to write inside
  it (`FootageGuard`), and the tools that read it snapshot the tree before and after a run and report
  any change. Retention and cleanup jobs work on the work area only.
- A site file declares `data_class: campus` (the default) or `public`. On a campus site, the live
  platform and the agent refuse every model host outside the lab network. Campus data trains on the
  lab workstation. Batch jobs on campus footage may also run on Kaggle in private datasets that are
  deleted after use. Hugging Face holds public data only.
- Face recognition is one channel of Module 2. Identities stay pseudonymous everywhere in the
  platform, and no mapping to real names leaves the lab machine. There is no emotion or intent
  inference. Attire is a search attribute, never an alert rule.
- Alert push on a campus site is content free: a fixed message and the alert id.
- Every model, tool and dataset carries a licence tag (`product` or `research`, `docs/LICENCES.md`).
  The research build may load both kinds; a product build refuses `research` bundles.
- Results come only from real model runs. Scripted planner, synthetic footage and stand-in model
  numbers are never reported.

`CLAUDE.md` holds every decision, and `docs/PROJECT_GUIDE.md` explains the whole project to a newcomer.

## Setup

You need Git. For the setup without Docker you also need Python 3.11 or newer and Node 22. For the
setup with Docker you need Docker Desktop (Windows, macOS) or Docker Engine with the compose plugin
(Linux). FFmpeg is optional (ffprobe is used when present; PyAV is the fallback).

On a fresh clone, `python scripts/setup_dev.py` does the whole setup without Docker,
`python scripts/check_env.py` shows what is ready, and `python scripts/run_demo.py` starts the demo
(`docs/SETUP.md`). The manual steps follow.

### Without Docker

```bash
git clone https://github.com/Tamkeen-Sara/parallax.git && cd parallax
python -m venv .venv
# Windows (PowerShell): .\.venv\Scripts\activate     Linux and macOS: source .venv/bin/activate
pip install -e ".[serve,dev]"
cd frontend && npm install && npm run build && cd ..
cp .env.example .env                     # optional; every variable is explained inside
```

Optional extras, by machine:

| Extra | When | What it adds |
| --- | --- | --- |
| `perception` | GPU workstation | RF-DETR, RTMPose and onnxruntime-gpu for real footage |
| `train` | training and bundle export | PyTorch, open_clip, ONNX export |
| `data` | dataset fetchers and Kaggle runs | kaggle, huggingface_hub |
| `postgres` | PostgreSQL store | psycopg |
| `alerts` | Firebase push | google-auth |
| `auth` | Google sign in | google-auth, requests |

For example: `pip install -e ".[serve,dev,perception,postgres,alerts]"` on the lab workstation.
On Windows, set `PYTHONUTF8=1` before running scripts.

Check the installation:

```bash
python -m pytest -q                      # CPU only, no network
cd frontend && npm test && cd ..         # web app tests
```

Run the demo on synthetic footage:

```bash
parallax demo footage        # render a 3-camera, 2-day scene with ground truth (about 1.5 minutes)
parallax reid calibrate      # calibrate Module 2 on day 1
parallax demo run            # every tier headless, then evaluation and replay, with a printed summary
parallax serve               # live pipeline, API and web app on http://localhost:8000
```

Run the public sites. Their data comes from `scripts/fetch_chirla.py` and the site A replay described
in `docs/mvp/BLOCKERS.md`:

```bash
parallax serve --site configs/sites/meva_a.yaml --site configs/sites/chirla.yaml --port 8000
parallax serve --site configs/sites/meva_a.yaml --no-live      # stored results only, no live replay
```

The same targets are in the `Makefile` (`make install`, `make web`, `make demo`, `make serve`, `make test`, `make eval`).

### With Docker

`docker-compose.yml` defines the platform and four optional services, each behind a profile:

| Service | Profile | Port | Purpose |
| --- | --- | --- | --- |
| `parallax` | (always) | 8000 | API, live pipeline and the built web app (CPU image) |
| `postgres` | `postgres` | 5432 | PostgreSQL 16 with pgvector |
| `ollama` | `agent` | 11434 | The local reasoning model server (OpenAI compatible) |
| `prometheus` | `monitoring` | 127.0.0.1:9090 | Scrapes `/metrics` of the platform |
| `grafana` | `monitoring` | 127.0.0.1:3001 | Dashboard "Parallax live pipeline" |

The platform alone, on the synthetic demo:

```bash
docker compose build parallax
docker compose run --rm parallax parallax demo footage     # writes into ./data and ./runs on the host
docker compose up -d parallax                              # http://localhost:8000
docker compose logs -f parallax
```

Choose another site with `PARALLAX_SITE`, for example `PARALLAX_SITE=configs/sites/meva_a.yaml docker
compose up -d parallax`. The `data`, `runs` and `artifacts` folders are mounted from the host, and site
files are mounted read only. To give the container campus footage, uncomment the footage line in
`docker-compose.yml`. It mounts the footage read only, and the only copy stays outside the container.

With PostgreSQL:

```bash
docker compose --profile postgres up -d --wait postgres
# set PARALLAX__STORE__URL=postgresql://parallax:parallax@postgres:5432/parallax for the container
# (or postgresql://parallax:parallax@localhost:5432/parallax for a server run without Docker)
docker compose up -d parallax
```

The store creates and migrates its tables itself (Alembic). `parallax db current --site <site>` shows
the revision, and `make test-postgres` runs the whole suite on PostgreSQL.

With the local reasoning model:

```bash
docker compose --profile agent up -d ollama
docker compose exec ollama ollama pull qwen3:4b       # qwen3:8b on the lab workstation
```

Then set `agent.provider: openai_compatible` and `agent.base_url: http://localhost:11434/v1` (or
`http://ollama:11434/v1` from inside the compose network) and `agent.model` in the site file. Without
a GPU the model runs on the CPU, which is slow but keeps every prompt on the machine. Without any
model server, a scripted planner runs the agent loop and labels every case `scripted-offline-planner`.
The vision model (Qwen3-VL-2B) and an alternative text model can run with llama.cpp:
`docker compose -f docker-compose.models.yml up -d vlm llm` (CPU) or `docker-compose.models.gpu.yml` (GPU).

With monitoring:

```bash
python scripts/monitoring_token.py                    # writes runs/monitoring/metrics_token
# start the platform with PARALLAX_METRICS_TOKEN_FILE=runs/monitoring/metrics_token
docker compose --profile monitoring up -d             # Prometheus :9090, Grafana :3001
```

Grafana's admin password comes from `GRAFANA_ADMIN_PASSWORD` in `.env`. `/metrics` answers only with
the bearer token, and both monitoring ports listen on this machine only.

Stop everything with `docker compose --profile postgres --profile agent --profile monitoring down`.
Add `-v` only if you mean to delete the database, model and dashboard volumes.

### Accounts

Passwords come from an environment variable, never the command line:

```bash
PARALLAX_NEW_PASSWORD='a long passphrase' parallax annotate add-user --pseudonym admin01 --roles admin
PARALLAX_NEW_PASSWORD='another passphrase' parallax annotate add-user --pseudonym ann01 --roles annotator
parallax users approve op01 --roles operator --on meva_a   # roles per site; leave out --on for every site
```

The roles are `viewer`, `operator`, `annotator`, `adjudicator`, `site_admin` and `admin`
(`docs/CONTRACTS.md`, section 5). In Docker, prefix the commands with `docker compose run --rm parallax`.

### Alerts and browser push

Alert rules, delivery and the Notifications page work without any extra service. Browser push needs
a Firebase project:

- In `.env`, set `PARALLAX__ALERTS__PUSH`, `PARALLAX__ALERTS__FCM_PROJECT_ID` and
  `PARALLAX__ALERTS__FCM_CREDENTIALS_FILE`. The service account file stays outside the repository.
  Set `PARALLAX__ALERTS__WEB_BASE_URL` to the public HTTPS address of the web app, so a notification
  can link back to its alert.
- In `frontend/.env.local`, which git ignores, set the `VITE_FIREBASE_*` web values and the VAPID key.
  Then rebuild the web app.
- Open Notifications in the browser and press "Turn on notifications". `scripts/p1_push_rules.py`
  sets one push rule for every alert kind, so each kind can be tested with the test-signal endpoint.

### Lab workstation

- Set `PARALLAX_FOOTAGE_ROOTS` to the campus footage folder, so every command refuses to write there,
  and deny write rights on that folder with `icacls`.
- Install the `perception` extra and use `detector: rfdetr` and `pose: rtmpose` in the site file.
- Run the reasoning model locally (`ollama serve` with `qwen3:8b`, or vLLM) and the vision model
  Qwen3-VL-2B with vLLM on the lab network (`agent.vlm_base_url`).
- For Kaggle runs, keep the API token outside the repository and point `KAGGLE_API_TOKEN` at it.

## Running and stores

Every site has its own store (database, event log, evidence and accounts), and every row carries its
site, so sites may share one database. One server can host several sites; the web app has a site
picker, and the API takes `?site=<site id>`.

| Site file | Data |
| --- | --- |
| `configs/sites/demo.yaml` | Synthetic demo footage (tests of the integrated system, never results) |
| `configs/sites/meva_a.yaml` | MEVA site A, public (`meva_a` in `configs/sites/index.yaml`) |
| `configs/sites/chirla.yaml` | CHIRLA site B, public (`chirla_b`) |
| `configs/sites/campus_real.yaml` | Recorded SEECS footage, lab machine only, not in git |

Recorded footage runs in `live.mode: replay`: every frame is processed in order, so two runs of the
same footage, bundles and config give the same ids and events (`parallax log digest --site <site>`
fingerprints a run). Live cameras use `live.mode: realtime`. A server keeps its store across restarts.
`--reset` wipes it on start and keeps the accounts. `parallax reset --site <site>` does the same after asking.

```bash
parallax campus run --video <path> --out <work_dir> --plan-only   # plan, disk check and time estimate
parallax campus run --video <path> --out <work_dir>               # resumable windows
```

## Evaluation

```bash
parallax eval run --all                  # every suite that has its data and bundle on this machine
parallax eval run --site meva_a          # one site; writes results/eval_meva_a.json
```

Suites live in `configs/suites/`. A suite without its data or bundle is listed as not scored, with
the reason. The gate suites decide whether a bundle may be promoted. `docs/EVALUATION.md` and
`docs/METRICS.md` define every measure.

## Training and bundles

Every model enters the platform as a bundle (`manifest.json`, weights, `eval.json`,
`calibration.json`) written by `export_bundle` at the end of a Kaggle notebook (`notebooks/kaggle/`).

```bash
parallax train run --config configs/training/reid_clip.yaml --backend kaggle   # push, wait, pull, import
parallax bundle import bundle.zip --promote    # validates, runs the gate suites, pins the version
parallax bundle list
```

Weights are never copied into the code tree by hand. `python scripts/check_licences.py` fails if a
config names a component missing from `docs/LICENCES.md`. See `docs/TRAINING.md`.

## Campus footage, ground truth and annotation

```bash
parallax data index <footage_root> --out <work_dir>    # read-only index: start times, origin, clock offsets
parallax data sample --index <work_dir> --timetable configs/timetable/seecs_fall2026.csv \
    --rooms configs/timetable/seecs_rooms.csv --out <work_dir>/ground_truth_plan.csv
parallax annotate tasks                                # list and validate the label task specs
parallax annotate run --task identity_pair --records records.jsonl
```

Clips are references `(video_id, start_s, end_s)`. Pixels are materialised in the work area only
when a stage needs them. Ground truth is annotated in CVAT with the menu in
`configs/annotation/cvat/person_track.json`, following `docs/ANNOTATION_GUIDELINES.md`. The
annotation engine proposes, a judge checks and people decide. See `docs/REAL_FOOTAGE.md`, `docs/gt/`,
`docs/ANNOTATION.md` and `docs/CVAT.md`.

## Repository map

```
parallax/core/          spine: schemas, store, hash-chained log, bundles, labels, footage guard, licences, timetable
parallax/perception/    video feeds, RF-DETR and fallback detectors, ByteTrack, RTMPose
parallax/modules/       Module 1 anomaly, Module 2 reid, Module 3 search
parallax/live/          live runtime (three tiers) and the activity log
parallax/orchestrator/  reasoning agent, evidence board, model clients, guardrails, replay
parallax/pipelines/     data, annotation, training, evaluation, ground truth
parallax/alerts/        alert rules, delivery and Firebase push
parallax/api/           FastAPI REST and WebSocket, sign in, metrics
frontend/               React, TypeScript and Vite web app (theme in src/theme)
configs/                sites, suites, calibration, monitoring, annotation tasks, training, timetable templates
scripts/                footage audit, ground truth, annotation, evaluation and lab GPU jobs
notebooks/kaggle/       training notebooks and export cells
results/                every results table, with the run that produced it
docs/                   plan, contracts, guides, licences, operating runbook
```

## Documentation

- `docs/PROJECT_GUIDE.md`: the complete guide to the project, for a newcomer.
- `docs/SETUP.md`, `docs/OPERATING.md`, `running instructions.txt`: setup, runbook and troubleshooting.
- `docs/PROGRESS.md`, `docs/mvp/PHASE_A_SPEC.md`, `docs/mvp/BLOCKERS.md`: status, the current phase and its blockers.
- `CLAUDE.md`, `docs/IMPLEMENTATION_PLAN.md`: rules, decisions and the task plan.
- `docs/CONTRACTS.md`: interfaces between parts, the bundle contract, the API, time.
- `docs/EVALUATION.md`, `docs/METRICS.md`, `results/README.md`: measures and results.
- `docs/MODULE2.md`, `docs/TRAINING.md`, `docs/DATA.md`, `docs/REAL_FOOTAGE.md`, `docs/LABELS.md`,
  `docs/ANNOTATION.md`, `docs/ANNOTATION_GUIDELINES.md`, `docs/CVAT.md`, `docs/UI.md`, `docs/LICENCES.md`.

## Licence

Code under Apache-2.0. Public datasets are used under their own terms and are never committed.
Footage of real people from either institution never enters this repository.
