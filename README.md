# Parallax

An automated agentic platform for campus surveillance and person search. Final Year Project,
BS Data Science, NUST SEECS (2026 to 2027). Supervisor: Dr. Muhammad Moazam Fraz.
Co-supervisor: Muhammad Naseer Bajwa. Team: Tamkeen Sara, Sana Khan Khitran, Muhammad Furqan Raza.

Three analysis modules share one perception layer: anomaly detection (falls, fights, left
objects), long-term open-set person re-identification across cameras and days (appearance plus
gait), and natural-language person search. A three-tier cascade keeps cost low, and a reasoning
agent handles only uncertain cases and operator questions, citing verified evidence for every
sentence. Four automated pipelines (data, training, live, evaluation) connect only through
versioned artifacts and a shared store.

## Quick start

```bash
pip install -e '.[serve,dev]'
cd frontend && npm install && npm run build && cd ..
parallax demo footage        # synthetic 3-camera, 2-day footage with ground truth (about 1.5 minutes)
parallax serve               # open http://localhost:8000
```

`parallax serve` calibrates Module 2 on the first recording day if needed, then replays the
footage as live cameras. The web app shows the camera wall with identities drawn on every person,
the alert queue, agent cases with cited evidence, people with their cross-camera and cross-day
trajectories, search, the activity log, and the admin views (model registry, evaluation runs,
system metrics).

For a headless run with a printed summary and the evaluation suites:

```bash
parallax demo run
```

## What the prototype shows today

On the synthetic demo footage (three non-overlapping cameras, two days, seven people, several in
view at once, three people changing clothes overnight, one newcomer on day 2, a left bag and a
fall), with Module 2 calibrated on day 1 only:

| Measure | Result |
|---|---|
| Multi-camera identity, IDF1 over all cameras and both days | 0.87 |
| Identity precision (wrong-id rate) | 0.999 (0.001) |
| Newcomers given a new id instead of an existing one | 1.0 |
| People keeping their id across days, including after a change of clothes | 1.0 |
| Fall detected, confirmed at Tier 2, alerted, explained by the agent | yes |
| Left bag escalated to the agent, owner identified and traced | yes |
| Agent sentences citing only verified evidence | 1.0 |
| Cases replayed exactly from the hash-chained log | 5 of 5 |
| Pipeline latency per frame on a laptop CPU (ground-truth boxes) | about 1.3 ms |

These numbers are a working test of the integrated system, not research results. The footage
is synthetic, detection uses ground-truth boxes, and the appearance and gait models are
weight-free stand-ins until the trained bundles arrive. With background-subtraction detection
instead of ground-truth boxes, the colour baseline drops sharply (IDF1 0.27), which is why the
production stack is RF-DETR with the fine-tuned CLIP-ReID bundle. `CLAUDE.md` lists every
stand-in and how it is replaced.

## How Kaggle training plugs in

Notebooks end with `export_bundle(...)`, which writes a validated `bundle.zip`. On the
workstation:

```bash
parallax train run --config configs/training/reid_clip.yaml --backend kaggle   # push, wait, pull, import
parallax bundle import bundle.zip --promote                                    # or import a downloaded zip
```

The gate runs the module's evaluation suites and promotes the bundle only if every gate suite
passes without regression; the live pipeline then loads it. See `docs/TRAINING.md`.

## Repository map

```
parallax/core/          shared spine: schemas, store, hash-chained log, bundles and registry, bus
parallax/perception/    video feeds, RF-DETR and fallback detectors, ByteTrack, RTMPose
parallax/modules/       Module 1 anomaly, Module 2 reid, Module 3 search
parallax/live/          live runtime (three tiers) and the activity log
parallax/orchestrator/  reasoning agent, evidence board, model clients, guardrails, replay
parallax/pipelines/     data, training and evaluation pipelines
parallax/api/           FastAPI REST and WebSocket
parallax/demo/          synthetic footage and the headless demo
frontend/               React, TypeScript and Vite operator console
configs/                sites, evaluation suites, data manifests, training configs
notebooks/kaggle/       thin training notebooks and export cells for existing notebooks
docs/                   contracts, Module 2 design, training, data, evaluation, real footage
```

## Documentation

- `CLAUDE.md`: decisions, architecture map, stand-ins, next work.
- `docs/CONTRACTS.md`: interfaces between parts, the bundle contract, the API.
- `docs/MODULE2.md`: multi-person, long-term Re-ID design and how to read its results.
- `docs/TRAINING.md`, `docs/DATA.md`, `docs/EVALUATION.md`: the offline pipelines.
- `docs/REAL_FOOTAGE.md`: running on CHIRLA, CUHK Avenue and the two campus sites.

## Licence

Code under Apache-2.0. Public datasets are used under their own research terms and are never
committed. Footage of real people from either institution never enters this repository.
