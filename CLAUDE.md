# Parallax: guide for Claude Code

Read this file first in every session, then `docs/IMPLEMENTATION_PLAN.md`. This file explains what
the project is, how the code maps to the architecture, which parts are real and which are
stand-ins, and what to build next.

## Rules that override everything else

1. The campus footage folder is read only. It is the only copy and there is no backup. No code
   may write, move, rename, touch or delete anything inside it. Every script that reads it refuses
   an output path inside the footage root (`parallax.core.footage.FootageGuard`), takes a snapshot
   of the tree (relative path, size, mtime) before and after a run, and reports any difference.
2. Retention, cleanup and cache jobs operate on the work area only. They reject any path under
   the footage root, and a test proves it.
3. Campus footage, frames and crops, people included, may be used in visual and design work:
   3D site views, prototypes, the frontend, artifacts and shareable pages (team decision
   DEC-05, v0.4). Apart from that, no footage, frame, crop or text derived from campus
   footage goes to an external model, training service or general API.
   Campus data (SEECS) is processed and trained only on this lab GPU, never on Kaggle or Hugging Face.
   Kaggle and Hugging Face are for public data only (decision DEC-10, v0.5, which replaces
   DEC-07, the decision that had allowed campus batch jobs on Kaggle). The live platform
   and the agent still refuse every model host outside the lab network on a campus site.
   A site file declares `data_class: campus` or `public`; the default is `campus`, and on a campus site the agent refuses every model host outside the lab
   network (`parallax.orchestrator.llm.check_egress`). Alert push through Firebase is allowed on a
   campus site only as a content-free notification: a fixed message and the alert id (team decision
   DEC-04, v0.4).
4. Face recognition is allowed as an identity channel (team decision DEC-03, v0.3). Identities stay
   pseudonymous (P17) everywhere in the platform; any mapping to real names stays on the lab machine.
   The one exception is a teacher (DEC-13, v0.6): the name the timetable gives a class's teacher may
   be linked to the person id labelled teacher in that teacher's classes, shown with that id and
   searched by name. Students are never named.
   No emotion or intent inference.
5. Never commit datasets, footage of real people, weights, evidence crops or API keys.
6. Never report scripted planner output, synthetic footage numbers or stand-in model numbers as
   results.

## The project

Parallax is a Final Year Project at NUST SEECS (BS Data Science, September 2026 to May 2027),
supervised by Dr. Muhammad Moazam Fraz, co-supervised by Muhammad Naseer Bajwa, built in the
MachVis lab. Proposal title: "Parallax: An Automated Agentic Platform for Campus Surveillance".
Track: Hybrid (research and market-oriented).

Team and ownership (latest team agreement DEC-02, v0.2, Master Plan section 15):
- Tamkeen Sara: Module 2 re-identification, the live pipeline, the agentic orchestrator and
  evidence board, offline evaluation, project coordination.
- Sana Khan Khitran: Module 1 anomaly detection (falls, open-set discovery), the activity log,
  the data pipeline, the annotation pipeline and the training pipeline.
- Muhammad Furqan Raza: Module 3 person search and reports, backend, web app and alerts, the
  evaluation suites, live system monitoring.

Research questions:
- RQ1: does the integrated, automated, agentic pipeline (anomaly detection, long-term Re-ID,
  natural-language search) improve campus security over manual CCTV monitoring?
- RQ2: how large is the gap between Western public-data models and Pakistani campus conditions,
  and how much does local fine-tuning close it?
- RQ3: can the reasoning agent produce verdicts whose explanations rest on verified evidence,
  abstain when evidence is insufficient, and be replayed exactly from the log?

Fixed decisions (do not change without the team):
- Shared perception runs once per frame: RF-DETR (detection), RTMPose (pose), ByteTrack
  (tracking), SigLIP 2 (embeddings).
- Licence tags. Every model, tool and dataset has a licence tag recorded in its bundle manifest
  or in `docs/LICENCES.md`, with the value `product` (Apache, MIT, BSD or similar) or `research`
  (academic only, non-commercial, GPL or AGPL, such as OpenGait gait code or Ultralytics models).
  The research build, which is what the Final Year Project and its papers use, may load any
  component whose terms allow research use. The product build loads `product` components only
  and refuses a `research` bundle at load time. GPL or AGPL code is never copied into this
  repository, it is used only as a separate program. Dataset terms are checked before use, and
  research only datasets are never redistributed. Keeping the tags is what lets the platform
  become a product later by swapping the few research components.
- Cameras do not overlap. Two sites: SEECS and an Islamic institute (held out for transfer).
- Face recognition is one channel of Module 2 (decision DEC-03, v0.3); ids stay pseudonymous such as P17.
  No emotion or intent inference. Attire is a search attribute and an evaluation slice, never an alert rule.
- Three-tier cascade: Tier 1 on every frame, Tier 2 specialist second look on flagged clips
  only (confident harm alerts at once), Tier 3 reasoning agent only for uncertain cases and
  operator questions.
- The agent is a genuine reasoning model run locally on the lab workstation (Qwen3 family behind
  an OpenAI-compatible server such as vLLM or Ollama), text only, with Qwen3-VL-2B on the lab
  network as its eyes (decision DEC-01, v0.2). The hosted API clients (Anthropic, Groq)
  remain only as an optional experiment on public data, off by default, and are refused on any
  campus site. Playbooks are guidance, never executed code.
- Gait (SkeletonGait, academic use only) is tagged `research`, so the product build refuses it.
  The licence tag rule above replaces the earlier Apache or MIT only rule and still needs team
  and supervisor agreement.
- Campus data is analysed by reference, never copied: a clip is `(video_id, start_s, end_s)` and
  pixels are materialised into the work area only when a stage needs them. Real campus file
  names are not trusted for time; the footage index (`parallax data index`) records each video's
  start time, where it came from, and a per-camera clock offset.
- Guardrails run in code: budgets, a confirmed harm is never downgraded, every sentence cites
  verified evidence, the agent never sends frames to a model host outside the lab network.
- Replay comes from the hash-chained log, not from model determinism.
- The activity log replaced the old attendance module: a summary per camera per window plus one
  entry per person, each linked to its frame.
- Module 2 is long-term, open-set and multi-person: appearance (CLIP-ReID recipe on CLIP
  ViT-B/16) plus gait (SkeletonGait on RTMPose keypoints), per-camera normalisation, reliability
  routing with abstention, bounded outfit profiles, Hungarian joint assignment, verdicts known,
  unknown (auto-enrolled provisional id) or ambiguous.
- PostgreSQL with pgvector in production; SQLite is the default for development.
- Public data trains on Kaggle free GPUs. Campus data trains only on the lab workstation, gated
  on an annotated dataset release id, never on raw footage. The platform runs on the lab GPU
  workstation.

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
- Agent: when no local model is reachable, `ScriptedPlanner` runs the loop and every case says
  `scripted-offline-planner`. It is not the reasoning agent and must never be reported as agent
  results.
- Database: SQLite is the default for development and tests. PostgreSQL with pgvector is ready
  (`store.url: postgresql://...`, schema by Alembic) and the suite passes on both.

## Commands

```bash
pip install -e '.[serve,dev]'            # add [perception] on the GPU workstation, [train] for training
parallax demo footage                    # render the synthetic 3-camera, 2-day footage with ground truth
parallax reid calibrate                  # site calibration of Module 2 on day 1 only
parallax demo run                        # every tier headless, then evaluation and replay, prints a summary
parallax campus run --video <path> --out <work_dir> --plan-only   # plan, disk check and time estimate; drop --plan-only to run in resumable windows
parallax serve --speed 1                 # live pipeline + API + web app on http://localhost:8000
cd frontend && npm install && npm run build   # build the web app that serve hosts
parallax eval run --all                  # the single evaluation command
parallax bundle import out/bundle.zip --promote
parallax train run --config configs/training/reid_smoke.yaml --smoke
parallax data run --manifest configs/data/demo.yaml --out data/releases
parallax data index <footage_root> --out <work_dir>   # read-only footage index of campus video
python -m pytest -q                      # CPU only, no network
```

For the reasoning model, run an OpenAI-compatible server on the workstation (for example
`ollama serve` with `qwen3:8b`, or vLLM) and set `agent.provider: openai_compatible` with its
`base_url`. For the vision tool, serve Qwen3-VL-2B with vLLM on the lab network and set
`agent.vlm_base_url`. A hosted API (`anthropic`, `groq`) works only on a `data_class: public`
site, as an experiment.

## Work log (from the project owner, strict)

Every finished task gets an entry in `worklog.md` at the repository root, in the same commit as the
task: date and time, task name, and two or three plain sentences in conceptual terms (what the problem
was and what was done about it), the way you would explain it to the owner. No line by line code detail.

## Writing and code conventions (from the project owner, strict)

- Never use em dashes or en dashes anywhere: code, comments, docs, UI text, commit messages.
- No emojis. No decorative banners or repeated symbol lines such as `=====` in comments.
- Comments and docs are complete, grammatical sentences, written for a BS Data Science reader.
- Writing should sound human and professional. FYP documents must stay under 10 percent on
  similarity and AI checks, so never paste generated prose into the report verbatim.
- Every module reaches the store through `Store`, every significant step is logged to the
  event log, and no score is returned without the ids of what produced it.
- Do not commit datasets, footage of real people, weights, evidence crops or API keys.
- Commits and pull requests carry only the project's own git identity. Never add a
  `Co-Authored-By` line, an AI attribution trailer, or any other mention of the assistant to a
  commit message or pull request description.

## Next work, in priority order

Phase A (version v0.4 onward) is defined in `docs/mvp/PHASE_A_SPEC.md`. It takes priority over the
list below wherever they differ; read it after this file.

`docs/IMPLEMENTATION_PLAN.md` is the authoritative task list (phases 0 to 4, each task with its
acceptance test, one commit per task). The items below are the model and data work inside it.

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
5. Furqan: export the IRRA-style matcher as `search/text_image`; Firebase push for alerts. The
   store already runs on PostgreSQL with pgvector (Phase A F4).
6. Run the agent with the local Qwen3 model and measure evidential soundness, abstention effect
   and replay on the orchestrator suite; compare with the scripted planner. A hosted model on
   public data is an optional ablation for paper P3.
7. Open items: decide how margin and thresholds transfer across sites; camera transition times
   (optional); live quality monitors with a hidden audit sample.

## Versions and decisions

The project is tracked in versions (v0.1 to v0.6 so far) with a git tag per version, and team
decisions are numbered DEC-01 onward. `docs/VERSIONS.md` maps every version and decision to its
dates and commit. Name versions and decision numbers, not dates, in new code, docs and commits.

## Decisions in v0.5: DEC-08 and DEC-09

- Ethics: the approval covers faces, the face channel of Module 2, photo search and annotation of campus footage. Identities stay pseudonymous in the platform.
- Licences: the project is not being promoted to a product for now, so research-licensed components may be used; the product and research tags stay in place for later.
- Second institution: not deferred. It is the generalisation test set. After the mid defense its footage is labelled with the semi-automatic and automatic annotation pipeline and the system, built and tested on SEECS ground truth, is evaluated on it.
- Ground truth release v1 is frozen in January 2027. Global identity linking starts now, on the clips already annotated (D001, D006).
- The mid defense (18 December 2026) is the FYP-I demonstration.
- Module 2 (DEC-09): the CHIRLA-tuned appearance bundle (2026.11.10-181557) stays in production for the demo. Module 2 results report two rows side by side: the surveillance-tuned model and the clothing-change model (2026.10.07-061608, Celeb-reID Rank-1 0.66, mAP 0.28), so the Celeb-reID gate failure is shown as a trade-off, not hidden.

## Decisions in v0.5: DEC-10

- DEC-07, the decision that let campus batch jobs run on Kaggle, is withdrawn. Campus data
  (SEECS) is processed and trained only on the lab GPU workstation from now on; Kaggle and Hugging Face
  stay public data only. Rule 3 above reflects this.

## Decisions in v0.6: DEC-11

- Module 3 search may match a person's sex, so a query such as "a woman in a white shirt" matches on
  the person described. The search attributes bundle carries a "Female" attribute for this; its
  threshold is the untuned PA-100K default, not one checked on a labelled validation split the way the
  attire thresholds are, so search pages say this attribute is less reliable than the others. There is
  still no age attribute for search. This does not change rule 4: identities stay pseudonymous, and
  nothing here is emotion or intent inference.

## Decisions in v0.6: DEC-12

- Teacher names from the university's published timetable are shown with each class across the
  platform: the Classes page, the live wall's class label and the timetable API. The names come from
  the git ignored offerings file (`configs/timetable/seecs_offerings_fall2026.csv`), so they stay on
  the lab machine and never enter the repository. Linking a teacher's name to a person id is DEC-13.

## Decisions in v0.6: DEC-13

- Decided by Tamkeen Sara as team leader, who confirmed that the ethics approval allows it: a
  teacher's name from the timetable may be linked to the Module 2 person id that is labelled teacher
  again and again during that teacher's own classes, shown with that id across the platform, and
  searched by name (for example "Dr. Moazam" in Search). Safeguards in code
  (`parallax/analytics/teachers.py`): only identified ids are linked, a link needs repeated teacher
  labels in the teacher's own classes, it records its evidence, starts as inferred, can be confirmed
  or rejected by an operator, a rejected link is never inferred again, and every name search and
  review is written to the event log. Only names the timetable gives as teachers are ever linked;
  students are never named. Timetables are per semester (`timetable.semesters`), so teachers, rooms
  and sections change with each semester's file.
