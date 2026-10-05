# Parallax: guide for Claude Code

Read this file first in every session. It explains what the project is, how the code maps to the
architecture, which parts are real and which are stand-ins, and what to build next.

## The project

Parallax is a Final Year Project at NUST SEECS (BS Data Science, September 2026 to May 2027),
supervised by Dr. Muhammad Moazam Fraz, co-supervised by Muhammad Naseer Bajwa, built in the
MachVis lab. Proposal title: "Parallax: An Automated Agentic Platform for Campus Surveillance".
Track: Hybrid (research and market-oriented).

Team and ownership (proposal Table 7.1):
- Tamkeen Sara: Module 2 re-identification, the agentic orchestrator and evidence board, the
  offline evaluation pipeline, project coordination.
- Sana Khan Khitran: Module 1 anomaly detection (falls, open-set discovery), the activity log,
  the data pipeline and the agentic annotation pipeline.
- Muhammad Furqan Raza: Module 3 person search and reports, backend, web application and alerts,
  the training pipeline, live system monitoring.

Research questions:
- RQ1: does the integrated, automated, agentic pipeline (anomaly detection, long-term Re-ID,
  natural-language search) improve campus security over manual CCTV monitoring?
- RQ2: how large is the gap between Western public-data models and Pakistani campus conditions,
  and how much does local fine-tuning close it?
- RQ3: can the reasoning agent produce verdicts whose explanations rest on verified evidence,
  abstain when evidence is insufficient, and be replayed exactly from the log?

Fixed decisions (do not change without the team):
- Shared perception runs once per frame: RF-DETR (detection), RTMPose (pose), ByteTrack
  (tracking), SigLIP 2 (embeddings). Apache or MIT licences only, because the platform is meant
  to become a product; no AGPL Ultralytics models.
- Cameras do not overlap. Two sites: SEECS and an Islamic institute (held out for transfer).
- No face recognition, no names, pseudonymous ids such as P17. No emotion or intent inference.
- Three-tier cascade: Tier 1 on every frame, Tier 2 specialist second look on flagged clips
  only (confident harm alerts at once), Tier 3 reasoning agent only for uncertain cases and
  operator questions.
- The agent is a genuine reasoning model reached through an API (budgeted as Claude Haiku 4.5),
  text only, with a local open-weight fallback (Qwen3 family) and Qwen3-VL-2B on the lab
  workstation as its eyes. Playbooks are guidance, never executed code.
- Guardrails run in code: budgets, a confirmed harm is never downgraded, every sentence cites
  verified evidence, frames never leave the lab network.
- Replay comes from the hash-chained log, not from model determinism.
- The activity log replaced the old attendance module: a summary per camera per window plus one
  entry per person, each linked to its frame.
- Module 2 is long-term, open-set and multi-person: appearance (CLIP-ReID recipe on CLIP
  ViT-B/16) plus gait (SkeletonGait on RTMPose keypoints), per-camera normalisation, reliability
  routing with abstention, bounded outfit profiles, Hungarian joint assignment, verdicts known,
  unknown (auto-enrolled provisional id) or ambiguous.
- PostgreSQL with pgvector in production; SQLite is the default for development.
- Training runs on Kaggle free GPUs; the platform runs on the lab GPU workstation.

## How the code maps to the architecture boards

| Board | Code |
|---|---|
| Four pipelines, one spine | `parallax/core/` (schemas, store, hash-chained log, bundle registry, bus, context) |
| P1 data pipeline and annotation | `parallax/pipelines/data/`, CLI `parallax data` |
| P2 training pipeline | `parallax/pipelines/training/`, `notebooks/kaggle/`, CLI `parallax train` and `parallax bundle` |
| P3 live pipeline | `parallax/live/runtime.py`, `parallax/perception/`, `parallax/modules/` |
| Agentic orchestrator | `parallax/orchestrator/` (agent, board, llm clients, replay, playbooks) |
| P4 evaluation and observability | `parallax/pipelines/evaluation/`, `configs/suites/`, CLI `parallax eval`, `/metrics` |
| Module 1 | `parallax/modules/anomaly/module.py` (runtime; models arrive as bundles) |
| Module 2 | `parallax/modules/reid/` (tracklets, embedders, gait, gallery, calibrate, module) |
| Module 3 | `parallax/modules/search/module.py` |
| Activity log | `parallax/live/activity.py` |
| Web app, API and alerts | `parallax/api/app.py`, `frontend/` (React, TypeScript, Vite) |

Interfaces between parts are fixed in `docs/CONTRACTS.md`. Change a contract only deliberately and
update every side in the same commit.

## The plug-and-play rule for Kaggle

Every model enters the platform as a bundle (`manifest.json`, weights, `eval.json`,
`calibration.json`), written by `parallax.core.bundle.export_bundle` at the end of a notebook.
`parallax bundle import <zip> --promote` validates it, runs the gate suites and pins it. Modules
load the production version through `ctx.bundle_dir(module, component)`. Teammates adopt this
with the export cells in `notebooks/kaggle/`. Never copy weights into the code tree by hand.
See `docs/TRAINING.md`.

## What is real and what is a stand-in

Real and tested: the spine, bundle contract and registry, all four pipelines, the tracklet purity
check, adaptive crop selection, two-channel scoring with routing and abstention, joint
assignment with co-occurrence constraints, open-set enrolment and provisional merging, site
calibration, the cascade, the activity log, the agent loop, evidence board, guardrails, replay,
the API and the web app.

Stand-ins that keep the platform runnable before the real models exist. Each one is replaced
by registering a bundle or switching a config value, with no code change elsewhere:
- Appearance: `HistogramEmbedder` until a `reid/appearance` bundle (CLIP-ReID) is promoted.
- Gait: `HeuristicGait` (body proportions, stride frequency, arm swing) until a `reid/gait`
  bundle (SkeletonGait) exists. It is view dependent and weak on real footage.
- Fall Tier 2: a transparent persistence rule until Sana's `anomaly/fall` bundle is registered.
  A bundle may ship its own `features.py`, so her feature recipe travels with the weights.
- Search: colour attributes from a foreground mask until Furqan's `search/text_image` bundle.
- Detection on the synthetic demo: `sidecar` ground-truth boxes (the standard ground-truth-boxes
  protocol). `motion` (background subtraction) works without weights but is poor in crowds.
  Use `rfdetr` and `rtmpose` on real footage.
- Agent: when no API key or local model is reachable, `ScriptedPlanner` runs the loop and every
  case says `scripted-offline-planner`. It is not the reasoning agent and must never be reported
  as agent results.

## Commands

```bash
pip install -e '.[serve,dev]'            # add [perception] on the GPU workstation, [train] for training
parallax demo footage                    # render the synthetic 3-camera, 2-day footage with ground truth
parallax reid calibrate                  # site calibration of Module 2 on day 1 only
parallax demo run                        # every tier headless, then evaluation and replay, prints a summary
parallax serve --speed 1                 # live pipeline + API + web app on http://localhost:8000
cd frontend && npm install && npm run build   # build the web app that serve hosts
parallax eval run --all                  # the single evaluation command
parallax bundle import out/bundle.zip --promote
parallax train run --config configs/training/reid_smoke.yaml --smoke
parallax data run --manifest configs/data/demo.yaml --out data/releases
python -m pytest -q                      # 134 tests, CPU only, no network
```

Set `ANTHROPIC_API_KEY` to use Claude as the reasoning model. For the local fallback, run an
OpenAI-compatible server (for example `ollama serve` with `qwen3:8b`) at the configured URL. For
the vision tool, serve Qwen3-VL-2B with vLLM on the lab network and set `agent.vlm_base_url`.

## Writing and code conventions (from the project owner, strict)

- Never use em dashes or en dashes anywhere: code, comments, docs, UI text, commit messages.
- No emojis. No decorative banners or repeated symbol lines such as `=====` in comments.
- Comments and docs are complete, grammatical sentences, written for a BS Data Science reader.
- Writing should sound human and professional. FYP documents must stay under 10 percent on
  similarity and AI checks, so never paste generated prose into the report verbatim.
- Every module reaches the store through `Store`, every significant step is logged to the
  event log, and no score is returned without the ids of what produced it.
- Do not commit datasets, footage of real people, weights, evidence crops or API keys.

## Next work, in priority order

1. Train the real Module 2 appearance model on Kaggle with `notebooks/kaggle/parallax_reid_train.ipynb`
   (Market-1501 first, then Celeb-reID), import and promote it, then recalibrate with
   `parallax reid calibrate` on CHIRLA. The first real run will exercise code paths that only
   ran with the tiny test backbone (CLIP position-grid resize, fp16).
2. Real demo footage: `scripts/fetch_chirla.py` (needs HF_TOKEN with CHIRLA access accepted) and
   `scripts/fetch_avenue.py`; write `configs/sites/chirla.yaml` with `detector: rfdetr`, `pose: rtmpose`.
   CHIRLA provides ground-truth identities across cameras and months for the MTMC suite.
3. Export SkeletonGait from OpenGait to ONNX as a `reid/gait` bundle (input `[1, T, 17, 3]`
   normalised keypoints) and check keypoint shift between RTMPose and its training data.
4. Sana: add the Module 1 export cell to the v3 notebook so `anomaly/fall` and
   `anomaly/aggression` arrive as bundles; port the aggression branch into `AnomalyModule`.
5. Furqan: export the IRRA-style matcher as `search/text_image`; move the store to PostgreSQL
   with pgvector (`Store.search` is the only place that changes); Firebase push for alerts.
6. Run the agent with a real model (Claude Haiku 4.5) and measure evidential soundness,
   abstention effect and replay on the orchestrator suite; compare with the scripted planner.
7. Open items: decide how margin and thresholds transfer across sites; camera transition times
   (optional); live quality monitors with a hidden audit sample.
