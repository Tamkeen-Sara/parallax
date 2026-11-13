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

`CLAUDE.md` holds the full list of decisions and `docs/IMPLEMENTATION_PLAN.md` the task plan.

## Setup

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
# the public datasets with the live wall (wipes events and studies, keeps accounts)
python -m parallax.cli.main serve --site configs/sites/campus.yaml --speed 2 --port 8000
# the public datasets, stored results only (keeps data; the Live wall stays off)
python -m parallax.cli.main serve --site configs/sites/campus.yaml --no-reset --no-live --port 8000
# the real campus recording: stored results and the live wall replaying the same footage
python -m parallax.cli.main serve --site configs/sites/campus_real.yaml --no-reset --speed 1 --port 8001
# local vision and reasoning models in Docker (CPU)
docker compose -f docker-compose.models.yml up -d vlm llm
```

`--no-reset` keeps the store and `--no-live` skips the replay. Without `--no-reset` a server wipes its
store on start and keeps only the accounts. Login cookies are shared between ports on one host name,
so use a second browser profile when two stores are open.

The real recording lives in `data/Footage`, which is read only and ignored by git. Build the
perception cache with `scripts/build_window_cache.py`, label it with `parallax annotate auto`, and
render an annotated video with `parallax annotate render-video`. Nothing derived from it leaves this
machine.

## What is real today

| Part | State |
|---|---|
| Module 2 appearance | CLIP-ReID recipe on CLIP ViT-B/16, trained on Kaggle: rank-1 0.939 and mAP 0.878 on Market-1501; staged in the registry, not yet promoted |
| Module 1 falls | Pose-window classifier trained on Le2i and checked on UR Fall; in production |
| Module 3 search | CLIP ViT-B/32 fine-tuned on RSTPReid, rank-1 0.48 on its test set; in production |
| Gait | Heuristic stand-in until a SkeletonGait bundle exists (research licence only) |
| Reasoning agent | Local Qwen3 model through an OpenAI-compatible server; without one, a scripted planner that is labelled on every case and never reported as results |
| Annotation engine | Running on public CHIRLA pairs: Module 2 abstains on 17.8 percent and is right on 79.3 percent of the pairs it commits to (`results/annotation_engine.json`) |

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
parallax/core/          spine: schemas, store, hash-chained log, bundles, labels, footage guard, licences
parallax/perception/    video feeds, RF-DETR and fallback detectors, ByteTrack, RTMPose
parallax/modules/       Module 1 anomaly, Module 2 reid, Module 3 search
parallax/live/          live runtime (three tiers) and the activity log
parallax/orchestrator/  reasoning agent, evidence board, model clients, guardrails, replay
parallax/pipelines/     data (footage index, reference clips), annotation, training, evaluation
parallax/api/           FastAPI REST and WebSocket, sign in, annotation review endpoints
frontend/               React, TypeScript and Vite web app (theme in src/theme)
configs/                sites, annotation tasks, label mappings, suites, data manifests, training
scripts/                footage audit, annotation runs, licence and contrast checks
notebooks/kaggle/       training notebooks and export cells
docs/                   plan, contracts, labels, annotation, UI, licences, operating guide
```

## Documentation

- `CLAUDE.md`: rules, decisions, architecture map, stand-ins, next work.
- `docs/IMPLEMENTATION_PLAN.md`: phases and tasks with their acceptance tests.
- `docs/OPERATING.md`: runbook for running, importing models and retraining.
- `docs/CONTRACTS.md`: interfaces between parts, the bundle contract, the API, time.
- `docs/LABELS.md`, `docs/ANNOTATION.md`: the label schema and the annotation engine.
- `docs/UI.md`: the design system and the review screen.
- `docs/LICENCES.md`: the licence register.
- `docs/MODULE2.md`, `docs/TRAINING.md`, `docs/DATA.md`, `docs/EVALUATION.md`, `docs/REAL_FOOTAGE.md`.

## Licence

Code under Apache-2.0. Public datasets are used under their own terms and are never committed.
Footage of real people from either institution never enters this repository.
