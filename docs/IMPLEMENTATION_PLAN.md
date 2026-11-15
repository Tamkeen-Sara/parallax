# Parallax implementation plan for Claude Code

Read `CLAUDE.md` first, then this file. This plan has two directions that run in parallel.

- Direction A: analyse the campus footage safely, build the footage index, and prepare labels and annotation.
- Direction B: finish everything else on public data, so that only campus data and campus labels remain to be swapped in.

The two directions meet at the swap test in Phase 3.

## 0. Rules that override everything else

1. The campus footage folder is read only. It is the only copy and there is no backup. No code may write, move, rename, touch or delete anything inside it. Every script must refuse an output path inside the footage root, take a snapshot of the tree (relative path, size, mtime) before and after a run, and report any difference.
2. Retention, cleanup and cache jobs operate on the work area only. They must reject any path under the footage root, and a test must prove it.
3. No footage, frame, crop or text derived from campus footage goes to any external service, cloud model or general API. Campus data trains only on the lab workstation. Kaggle and Hugging Face are for public data only.
4. No face recognition, no names, only pseudonymous ids. No emotion or intent inference.
5. Never commit datasets, footage of real people, weights, evidence crops or API keys.
6. Never write em dashes or en dashes anywhere: code, comments, docs, UI text, commit messages. No emojis. No banner comments or repeated symbol lines. Comments and docs are complete grammatical sentences written for a BS Data Science reader.
7. Never report scripted planner output, synthetic footage numbers or stand-in model numbers as results.
8. Change a contract in `docs/CONTRACTS.md` only deliberately, and update every side in the same commit.
9. Every module reaches the store through `Store`, every significant step is logged to the event log, and no score is returned without the ids of what produced it.
10. Keep tests passing. Run `python -m pytest -q` before every commit. CPU only, no network.

## 1. Current state and what is wrong

Real and tested: the spine, bundle registry, four pipelines, the cascade, the activity log, the agent loop, evidence board, guardrails, replay, the API and the web app, and Module 2 mechanics.

Stand-ins to remove: histogram appearance embedder, heuristic gait, persistence rule for falls, colour attribute search, sidecar detection on the demo, scripted planner, SQLite in production, and the unported aggression branch.

Mismatches with real footage:

- Timestamps are assumed to be in file names. Real footage has three naming styles and 697 digit only names that are counters.
- The pipeline copies clips. The disk is full, so it must use references.
- Motion alone prunes little on corridor cameras.
- `CLAUDE.md` is stale: old role split, hosted API model decision, Kaggle training without the campus data restriction.

## 2. Phase 0: foundations (target: before 13 November)

### Task 0.1 Correct CLAUDE.md and docs
- Update the role split: Tamkeen owns Module 2, live pipeline, orchestrator and evidence board, offline evaluation and coordination. Sana owns Module 1, activity log, data pipeline, annotation pipeline and training pipeline. Furqan owns Module 3, backend, web app and alerts, evaluation suites and live monitoring.
- Replace the hosted API model decision with the local model decision: Qwen3 family served locally, Qwen3-VL-2B as the vision tool. Keep the API client only as an optional public data experiment, off by default, with a test that the campus path never calls it.
- Add the campus data rule and the footage read only rule to the top of `CLAUDE.md`.
- Replace the old fixed decision of Apache or MIT licences only with the licence tag rule. Every model, tool and dataset carries a tag, `product` (Apache, MIT, BSD or similar) or `research` (academic only, non commercial, GPL or AGPL). The research build, used for the Final Year Project and papers, may load any component whose terms allow research use. The product build loads `product` components only. GPL or AGPL code is never copied into the repository and is used only as a separate program. Research only datasets are never redistributed. The wording is already drafted in `CLAUDE.md`; keep the two documents consistent.
- Acceptance: a grep test finds no em dash or en dash in the repo text files, and `CLAUDE.md` names the same owners as this plan.

### Task 0.2 Label schema
- Create `docs/LABELS.md` and `parallax/core/labels.py` with one schema version string (start at `0.1`).
- Classes: person box and track, pose (COCO-17), identity (pseudonymous id), clothing attributes including `outer_layer` and `coverage_level` (open, partial, full), severity (low, medium, high), free text description.
- Anomaly classes in version 0.1: fall, fight, abandoned object, loitering, climbing or trespass, running, crowd gathering or surge, unknown. The list is a candidate set built from public anomaly datasets and the plan. It must be revised after the first pre-screen review of real campus footage, so the schema keeps a `schema_version` and a migration note for every change. Scene dependent anomalies (an action that is normal in one place and abnormal in another) carry a `scene_dependent` flag.
- `concealing_attire` is an evaluation stratum derived from `coverage_level`. Code that makes a decision must not read it. Add a test that scans decision code for that name.
- Add one mapping file per public dataset under `configs/data/mappings/` (CHIRLA, Avenue, Le2i, UR Fall, RSTPReid, Market-1501, Celeb-reID).
- Acceptance: `parallax data validate-mapping` passes for every mapping, and a label file with an unknown class is rejected.

### Task 0.3 Footage index
- New stage `parallax/pipelines/data/footage_index.py` and CLI `parallax data index <footage_root> --out <work_dir>`.
- One row per video: camera code, source path (relative to the root), size, duration, start time, start time source (file name, creation tag, order, manual), clock offset seconds, status.
- Read only access with ffprobe or PyAV metadata. No file is opened for writing. The tree snapshot check runs before and after.
- Camera map in a config file `configs/sites/campus_cameras.yaml` for F01 to F10.
- Handle the three naming styles. For the digit only names, accept a resolver file produced by `inspect_bare_names.py` and mark times as `resolved` or `unresolved`. Unresolved files are indexed but excluded from time based features.
- Acceptance: a mock tree with all three naming styles indexes correctly, an output path inside the root is refused, and the snapshot report shows no change.

### Task 0.4 Reference clips
- Replace copying with references: a clip is `(video_id, start_s, end_s)`. Add `materialise(clip, work_dir)` that writes a proxy into the work area only when a stage needs pixels.
- All data pipeline stages accept references. Segmenting writes manifests, not files.
- Acceptance: a test runs segment and annotate on a mock tree and verifies that the number of bytes written outside the work area is zero.

### Task 0.5 Clock offsets
- Per camera clock offset field in the index, set by a manual override file `configs/sites/campus_clock_offsets.yaml`. The activity log and cross camera linking read corrected times.
- Acceptance: with an offset of 40 seconds applied, two simulated sightings reorder correctly.

### Task 0.6 Licence register
- Create `docs/LICENCES.md`, a table of every model, tool and dataset the project uses, with columns for name, version, licence, tag (`product` or `research`), where it is used and the date the terms were checked.
- Seed it with the shared perception models, the gait code, the local language and vision models, Grounded SAM 2, CVAT, Label Studio, X-AnyLabeling and every dataset in Task 1.9. Entries filled from memory are marked unverified until someone checks the model card or repository.
- Acceptance: `scripts/check_licences.py` fails if any bundle manifest or config names a component missing from the register.

## 3. Phase 1: end to end on CHIRLA with real models (target: 14 November to 8 December)

### Task 1.1 CHIRLA site with real perception
- Write `configs/sites/chirla.yaml` with `detector: rfdetr`, `pose: rtmpose`. Fetch with `scripts/fetch_chirla.py` (needs `HF_TOKEN` with access accepted) and `scripts/fetch_avenue.py`.
- Acceptance: `parallax serve --site configs/sites/chirla.yaml` shows tracks and poses with no sidecar boxes.

### Task 1.2 Real appearance bundle
- Run `notebooks/kaggle/parallax_reid_train.ipynb` on Market-1501 and then Celeb-reID. Import with `parallax bundle import <zip> --promote`.
- Watch the CLIP position grid resize and fp16 paths. Add tests that exercise them on a small real checkpoint.
- Run `parallax reid calibrate` on CHIRLA.
- Acceptance: Market-1501 rank-1 at least 85 (a proposal, not a published target), abstention curve on CHIRLA saved in `results/`, no `HistogramEmbedder` in the run log.

### Task 1.3 Local reasoning model
- Serve a Qwen3 model through an OpenAI compatible endpoint on the workstation (for example vLLM or ollama). Serve Qwen3-VL-2B for the vision tool and set `agent.vlm_base_url`.
- Add a test that the agent path makes no outbound call to a non-lab host.
- Acceptance: `parallax demo run` completes with the local model, no case says `scripted-offline-planner`, and the orchestrator suite reports evidential soundness and abstention effect.

### Task 1.4 Module 1 real bundles
- Add the `anomaly/fall` bundle (Le2i train, UR Fall test) and port the aggression branch into `AnomalyModule` from the `anomaly/aggression` bundle.
- Fit attribute model 1a on Avenue normal data per camera.
- Acceptance: fall F1 at least 0.70 on UR Fall when trained on Le2i, Avenue frame level AUC at least 0.85, both written to `eval.json`.

### Task 1.5 Module 3 real bundle
- Train the IRRA style matcher on RSTPReid in Kaggle, export `search/text_image`, wire it in, keep the claim check.
- Acceptance: the search suite passes and every sentence of a report cites a stored sighting.

### Task 1.6 Simulated annotator
- Add `parallax data simulate-review` that answers the review queue using ground truth, with a configurable error rate, so the whole annotation measurement path runs without people.
- Acceptance: at a 0 percent error rate agreement is 1.0, at 10 percent the measured kappa falls inside the expected range, and the agent accepted, edited and rejected counts are correct.

### Task 1.7 Annotation pipeline (engine), adapted from MAVEN

Goal: one pipeline labels one body of footage for every module, so each module gets the labels it needs without a separate pipeline. The design follows the structure of MAVEN (arXiv 2605.21917, NVIDIA, May 2026) and changes the parts that conflict with our rules.

What MAVEN does, as read from the paper:
- Stage 1 captions each video at three levels: a global caption (scene, time of day, baseline behaviour), a dense caption (timestamped events and the causal chain), and chunk captions of 5 to 30 seconds.
- Stage 2 consolidates the three levels into one intermediate record, the Multi-Scale Spatio-Temporal Event Description (MSTED), with a scene part, a localisation part and an Event of Focus part.
- Stage 3 generates multiple task formats (multiple choice, binary verification, open ended) from the MSTED only, never from the raw video, so every question is answerable from stated facts.
- An agent adapts the pipeline to a new domain by backward inference: from example target questions it derives what the MSTED must capture, then rewrites every prompt.
- A refinement loop classifies reviewer found errors into six categories (misinformation, hallucination, missing information, temporal error, spatial error, attribution error), traces each to the stage that caused it, and decides whether it is a prompt gap or a system limitation. Prompt gaps get rewritten prompts. System limitations get a structural change, for example adding event centred chunks when fixed chunking cut events in half.
- Human effort is small: 2 to 4 review rounds over 10 to 20 samples, about 1 to 2 hours per domain adaptation.

What MAVEN does not do, which matters for us:
- It uses cloud models (Gemini for captioning and synthesis, Claude Opus for the adaptation agent). Our rule forbids this for campus footage, so every model in our pipeline runs locally.
- It has no separate judge model and no hidden gold audit. Quality is spot checked by people and scored against a small human labelled set. Our judge and our audit are our own additions, and are measured, not assumed.
- It labels reasoning data for a video language model. Our labels train detectors, re-identification, search and anomaly models, so the derived outputs are different.

#### Build or reuse

| Part | Decision | Reason |
| --- | --- | --- |
| Stage 1 boxes, masks and tracks | Reuse Grounded SAM 2 (Apache 2.0) with local checkpoints only, alongside RF-DETR, RTMPose and ByteTrack already in the platform | Commodity capability. Do not use the Grounding DINO 1.5 or DINO-X variants, which call a cloud API. |
| Human correction of boxes and tracks | Reuse CVAT, self hosted (Task 1.10) | Mature box and track editor. Not worth rebuilding. |
| Event Record builder, label task specs, proposers, judge, routing, refinement loop | Build | This is the project's own contribution. |
| Review screen for identity pairs, attributes, event clips and search descriptions | Build our own (Task 2.3) | The study needs hidden gold, per item timing, no gold marker and randomised conditions, which are easiest to control in our own screen. Label Studio gets a one day trial in Task 1.10 and is adopted only if it passes every listed criterion. |
| Queue sampler, gold audit, measurement, simulated annotator, label release | Build | Specific to our measurement plan. |
| X-AnyLabeling (GPLv3) | Optional standalone helper for quick manual checks. Never embedded, never part of the pipeline | Licence tag `research`, separate program only. |
| Autodistill and Roboflow Auto Label | Not used | Roboflow's hosted version is cloud. Foundation model labelling fits common objects, not attire or anomalies. |

#### Pipeline stages

Data flow, with one module per arrow and every step logged to the event log:

1. Footage index (Task 0.3) gives video references.
2. Stage 1 perception on sampled frames: person boxes, masks, tracks, poses, objects (Grounded SAM 2 plus the shared perception).
3. Event Record builder: one record per clip from three levels. Scene level (camera, hour, layout, baseline behaviour from the camera profile). Track level (tracks, poses, attributes, motion, object events from Stage 1). Clip level (a local vision language model description of 5 to 30 second chunks).
4. Proposers, one per label task, read the Event Record only and write a proposal with a short written reason.
5. Judge (Task 1.8) returns accept, reject or unsure with its own reason.
6. Routing decides per task: always human, or auto accept above a measured threshold. Anomaly classes are always human.
7. Review queue sampler (Task 2.2) orders the human work and mixes in hidden gold.
8. Human review in the annotation screen (Task 2.3), or in CVAT for boxes and tracks (Task 1.10).
9. Measurement: accuracy against gold, agreement between annotators, accepted, edited and rejected rates for proposer and judge, hours spent.
10. Label store and release: versioned releases with a datasheet, the schema version, the Event Record ids behind every label, and per module training exports (identity pairs for appearance training, attribute tags for search, labelled clips for anomaly models).
11. Refinement loop proposals go to a person for approval. Nothing edits its own prompts unattended.

#### Data model

Tables in `Store`, each with the ids of what produced them: `annotation_item` (unit, clip or tracklet references, Event Record id, task name, schema version), `proposal` (item, model, prompt version, label, reason, confidence), `judgement` (proposal, judge, verdict, reason), `review` (item, annotator pseudonym, action, final label, timings, condition), `gold_item` (item, gold label, hidden flag), and `release` (version, schema version, counts, hash, datasheet path).

#### Label task specs

Each label task is one YAML file in `configs/annotation/tasks/` with: `name`, `module`, `unit` (frame, crop, tracklet, tracklet pair, clip, clip with text), `requires` (the Event Record fields it reads), `proposer` (model, prompt file, output schema), `judge` (see Task 1.8), `routing`, `view` (which review view the screen uses), `quality` (the metrics to report), and `schema_version`.

Seed task specs: identity pairs (Module 2), clothing attributes and `coverage_level` (Modules 2 and 3), fall, fight, abandoned object and other anomaly classes (Module 1, always human), search descriptions (Module 3), and unknown event clustering review.

#### Domain adaptation skill and refinement loop
- A script that, given a task spec and 10 to 20 example labels, derives by backward inference which Event Record fields are needed and drafts the proposer and judge prompts for review. It runs on the local model only.
- Reviewer corrections are classified with the six MAVEN categories plus two of ours, identity error and attribute error. Each error is traced to Stage 1 perception, Event Record construction, proposer, judge or spec, and marked prompt gap or system limitation. The pipeline writes a proposed prompt or structure change to a file for a person to approve.

#### Acceptance
- Adding a new label task needs one spec file and zero Python changes. A test adds a task named `demo_attribute` from a spec only and runs it through the simulated annotator.
- Every label in an output file carries the Event Record id and the field values it was derived from.
- Run on public data (Task 1.9) with ground truth, and write per task proposer accuracy, judge accuracy, accepted, edited and rejected rates, and the error taxonomy counts to `results/annotation_engine.json`.
- A test confirms the pipeline makes no outbound network call.
- A release can be built and re-read, and its hash matches.

### Task 1.8 Judge models and the judge protocol

The judge is a second model that reads the proposal, its written reason and the Event Record, and returns accept, reject or unsure with its own reason. It reduces human workload by ordering the queue and by auto accepting only the label types where it has been measured to be reliable.

Model choice, to be settled by measurement on public data once the workstation VRAM is known:

| Role | First choice | Alternatives | Notes |
| --- | --- | --- | --- |
| Proposer | Qwen3-VL-4B or 8B (Apache 2.0) | Qwen3-VL-2B if VRAM is tight | The 2B model is the fallback, not the target |
| Judge | A model from a different family than the proposer, so errors are less correlated: InternVL3.5 (4B or 8B, Apache 2.0 for the sizes checked) | Molmo2 (Apache 2.0, strong at video pointing, counting and tracking), SmolVLM2 (Apache 2.0, very small, for cheap first pass) | Verify each licence on its model card before use |
| Programmatic judge | Rules on the Event Record: track geometry, time order, co-occurrence, camera plausibility | none | Catches errors a language model misses, with no model cost |

Notes: the size and licence details above come from web surveys read in this session and must be confirmed on the official model cards. Gemma class models are not used because their licence is not Apache or MIT.

Protocol:
- Combine the programmatic judge and one model judge. A label is auto accepted only if both agree and the task spec allows auto accept.
- Measure each judge per label task on public data: agreement with ground truth, false accept rate (the dangerous number), and how it changes with the proposer's confidence.
- A task may auto accept only if the false accept rate on its public dataset is below a threshold set in the spec before the run. Anomaly classes never auto accept.
- Report the judge's rates next to human agreement, so a convenient judge cannot hide automation bias.

Acceptance: `parallax annotate judge-eval --task <name> --dataset <name>` writes the per task table, and a test checks that a task with a failing false accept rate refuses an auto accept routing setting.

### Task 1.9 Rehearsal datasets for every label task

Add fetch scripts and mapping files for the datasets below. Each script reads its licence text, writes it to `data/licences/`, and refuses to proceed without a confirmation flag for research only data. None of these datasets is stored in git.

| Label task | Dataset | What it gives | Licence note |
| --- | --- | --- | --- |
| Concealing and modest attire | IUST_PersonReId (Iran and Iraq: hijab, modest attire, mosques, campuses, markets, similar black attire in processions, seasonal variation) | The closest public match to our attire condition | Public per the paper. Confirm terms on the project page before use. |
| Cloth change and seasons | PRCC (221 identities, 3 cameras), LTCC (152 identities, 478 outfits, 12 cameras), DeepChange (long term, winter to summer, includes masks, hats and heavy winter clothes), CSCC (four seasons, severe clothing change) | Season shift and outfit change tests | Academic access, request required for some. Confirm. |
| Abandoned object | PETS2006 (7 scenes, abandonment events), ABODA (11 sequences: crowded, night, indoor and outdoor), AVSS 2007 i-LIDS abandoned baggage (easy, medium and hard) | Track rule evaluation and the abandoned object label task | Research and education only for AVSS. Never used for product training. |
| Campus anomalies | NWPU Campus (43 scenes, 28 anomaly classes, 16 hours, scene dependent anomalies, includes climbing and stealing), ShanghaiTech Campus, CUHK Avenue, IITB Corridor, Charlotte Anomaly Dataset (CHAD) | Scene dependent anomalies, label classes beyond Avenue | Academic. Confirm each. |
| Falls | Le2i, UR Fall | As before | As before |
| Fights and violence | RWF-2000, XD-Violence, UCF-Crime | Aggression bundle training | Named from memory, not checked in this session. Verify availability and terms. |
| Identity across cameras | CHIRLA, Market-1501, Celeb-reID | As before | As before |
| Text search | RSTPReid | As before | As before |

Honest gap: no public dataset found in this search is specifically of full face and body concealment such as niqab or burqa. IUST covers modest attire and hijab, and the cloth change sets cover outfit and season change. The full concealment stratum can only come from campus footage, annotated with the `coverage_level` label, plus a controlled stress test that masks the face and hair region of open attire images to see how much each evidence channel degrades. State this limit in every report on attire.

Acceptance: each dataset has a mapping file that validates, a readiness line in the swap test report, and a recorded licence file.

### Task 1.10 CVAT integration and the Label Studio trial

CVAT (self hosted):
- Add CVAT to the Compose stack. CVAT sees only proxy clips in the work area through reference clips, never the footage root.
- Wrap Grounded SAM 2 as a CVAT auto annotation function so Stage 1 output opens in CVAT for correction. Check first whether tracking auto annotation functions work in the free self hosted edition. If they do not, run Grounded SAM 2 outside CVAT and import its tracks (CVAT XML or COCO) into CVAT.
- Import corrected boxes and tracks back into `Store` with the ids of what produced them.
- Acceptance: a round trip on a CHIRLA clip (Stage 1, correct in CVAT, import) leaves tracks with the same ids and logs every step. No file under the footage root is touched.

Label Studio trial (one day, time boxed):
- Question: can Label Studio host the identity pair, attribute and event clip views for the study?
- It is adopted only if all of these hold: hidden gold injection indistinguishable from normal items, per item timing logged, per annotator condition randomisation, a same or different pair view, keyboard shortcuts, runs inside Compose, and the Apache core edition is enough without paid role features.
- Write the outcome and reasons to `docs/ANNOTATION_TOOL_DECISION.md`. The default is our own screen.

## 4. Phase 2: campus readiness (target: 9 to 29 December)

### Task 2.1 Pre-screen stage
- `parallax data prescreen` reads the index, samples frames at a configurable rate, runs motion plus a person detector, and writes a per video activity score and a time series. Read only. Resumable.
- Acceptance: runs on the mock tree, resumes after an interruption without recomputing finished videos, snapshot check shows no change.

### Task 2.2 Review queue sampler
- `parallax data queue` builds the review queue from scores: 40 percent by model uncertainty, 30 percent by diversity across camera and hour, 20 percent where the model and Tier 1 disagree, 10 percent random. Five percent hidden gold is mixed in and never marked as gold in the interface.
- Acceptance: the proportions match within tolerance on a test set, the hidden gold fraction is 5 percent, and the interface payload carries no gold flag.

### Task 2.3 Annotation review screen and study instrumentation

Goal: one review application for every label task that needs a person, built so the same screen produces the labels and the measurements for the annotation study. It reads items from the review queue (Task 2.2) and renders the view named in each task spec (Task 1.7).

Roles and access:
- Roles are `annotator`, `adjudicator` and `admin`. Annotators see only their assigned items and see their own history. Adjudicators see disagreements. Admins see the dashboard.
- Annotators are known by pseudonym in the store. Login is local to the lab network and uses accounts held in the lab database. Nothing in the screen leaves the lab network.
- Faces are blurred by default in every crop and clip the screen shows. A deliberate reveal action exists for identity pair tasks only when the task spec allows it, and every reveal is logged.

Views, one per `view` value in the task specs:
- Identity pair view: two tracklet strips side by side with the camera, time and gap between them, the proposer's verdict and reason, the judge's verdict and reason, and the choices same, different, cannot tell. A fourth option, bad tracklet, flags a purity problem.
- Attribute view: one crop strip with the proposed attributes as editable chips, including `coverage_level`, with the allowed values taken from the label schema in Task 0.2.
- Event clip view: a looping proxy clip with a timeline, the proposed class and a short reason, a class picker, and a start and end adjuster. Anomaly classes always land here and are never auto accepted.
- Description view: a clip or crop with the proposed search description and a text box, plus a checklist of the attributes the description must not contradict.
- Boxes and tracks are corrected in CVAT (Task 1.10). The screen only shows a link and a completion state for those items.

Interaction:
- Fully keyboard driven. `A` accept, `E` edit, `R` reject, `U` unsure, `Space` play or pause, `J` and `K` step back and forward, `N` next, `Z` undo the last action. A visible key legend can be toggled.
- Item order comes from the queue and never changes during a session. The screen shows the position in the queue, not the reason an item was chosen.
- The model's proposal and the judge's verdict are shown only in the assisted conditions of the study (below). In the blind condition the annotator sees the evidence only.

Instrumentation, written to the event log and to `review`:
- For every item: the time from first display to the final action, number of replays, edits made, final label, the condition, the annotator pseudonym, the screen version and the schema version.
- The hidden gold fraction is 5 percent, injected by the queue sampler. The payload sent to the browser carries no gold flag, and gold items are timed and rendered exactly like others.
- Idle time is excluded by a documented rule: a pause over 60 seconds with no input is recorded as idle and not counted.

Study conditions:
- Condition A: manual labelling with no proposal shown.
- Condition B: the proposal is shown and the annotator accepts, edits or rejects it.
- Condition C: the proposal and the judge's verdict are shown, with auto accepted items skipped when the routing allows it.
- Assignment of items to conditions is randomised per annotator with a fixed seed stored in the store, and a Latin square keeps each annotator from seeing the same items in more than one condition.
- A fraction of items is labelled by two annotators. Disagreements go to an adjudicator, and adjudicated labels become the gold used for the accuracy and agreement figures.

Dashboard, for admins:
- Items done per task and per annotator, median seconds per item per condition, accept, edit and reject rates, gold accuracy per annotator and per condition, agreement per task, queue backlog and the share of items skipped by auto accept.
- A button exports the study table (one row per review) as CSV to the work area. The export contains no frames and no pseudonym to name mapping.

Endpoints:
- `GET /annotate/next` returns the next item for the caller with no gold flag and no queue reason.
- `POST /annotate/submit` records the action, label and timings.
- `POST /annotate/undo` reverts the caller's last action.
- `GET /annotate/dashboard` for admins.
- `GET /annotate/export` for admins.

Tests and acceptance:
- A keyboard only run through ten items of each view works in an end to end test.
- Every action appears in the event log with the item id and the hash chain verifies after the run.
- A payload test confirms there is no gold flag, no queue reason and, in condition A, no proposal or judge field in any response to an annotator.
- A timing test confirms that idle time is excluded under the documented rule.
- The simulated annotator (Task 1.6) can drive the same endpoints and produce a study table whose columns match the real one.
- A randomisation test confirms the same seed gives the same assignment and that no annotator sees an item in two conditions.

### Task 2.4 PostgreSQL and pgvector stack
- Add `docker-compose.yml` with FastAPI, PostgreSQL with pgvector, Redis, Nginx serving the built web app, CVAT, MLflow, Prometheus and Grafana. `Store.search` is the only place that changes for vector queries.
- Acceptance: the full test suite passes against both SQLite and PostgreSQL, and `docker compose up` runs the demo.

### Task 2.5 Nightly scheduler
- A scheduler container that runs index refresh, pre-screen, queue build, database snapshot and retention, each logged. The retention job refuses any path under the footage root.
- Acceptance: a test passes a path under the footage root to the retention job and it exits with an error.

### Task 2.6 Licence field
- Add `licence` (`research` or `product`) to bundle manifests and to `docs/LICENCES.md` (Task 0.6). A manifest without the field is rejected at import.
- `parallax serve --build research` is the default and loads any bundle. `parallax serve --build product` refuses research bundles at load time and says which bundle it refused and why. Bundle import records the tag in the event log.
- Gait is `research` until a product licensed alternative is trained.
- Acceptance: a product build with the gait bundle fails with a clear message, a research build loads it, and importing a manifest with no licence field fails.

### Task 2.7 Image query tool
- Add `search_by_image` to the agent tools and the API. It masks faces before embedding, requires a reason string and a time and place window, rate limits per user, and logs every call.
- Acceptance: a call without a reason is rejected, a face region in the input is masked in the embedded crop (test with a synthetic face), and the log records the query.

### Task 2.8 New evaluation suites
- `configs/suites/attire_strata.yaml`: error rate per coverage level at a fixed operating point, with the success rule written in the file before any run.
- `configs/suites/season_shift.yaml`: enrol and calibrate on an earlier period, test on a later one.
- `configs/suites/outfit_cap.yaml`: identity consistency as K varies.
- `configs/suites/campus_strata.yaml`: per camera, per hour and per site tables, and the cross site gap.
- Acceptance: each suite runs on CHIRLA or on the IUST benchmark where available, and writes a report with its pass mark.

### Task 2.9 Coverage view
- API endpoint and page for coverage by camera and hour from the footage index, including where no camera can see.
- Acceptance: the numbers match the index totals on a mock tree.

### Task 1.11 Live replay of a held out public split
Everything so far runs in batch: train, calibrate, score. The platform must also work as a live system, with frames arriving second by second and passing through every stage. We prove both on the same public data.
- Choose a held out test split with ground truth: CHIRLA cam01 to cam03 for identities (identities or days disjoint from anything used for training or calibration, rule written in the split manifest), Avenue test videos for anomalies, Le2i for falls.
- Build `parallax replay --split <manifest> --speed 1`. A feeder reads the manifest and hands frames to the live runtime at real time (also 4x and 16x for tests) in the same form a camera source gives them: decoded frame, camera id, timestamp. The runtime must not be able to tell a replay from a camera. Every stage runs: perception, tracklets, Module 2, cascade, activity log, agent, alerts, web app and the review queue.
- Run the same split in batch and live, and write `results/live_vs_batch.json` with both sets of numbers (IDF1, wrong id rate, abstention rate, event recall, alert latency) and the difference.
- Acceptance: a 30 minute replay at speed 1 finishes with frames dropped below a budget stated in the file, per stage latency is on `/metrics`, the live and batch numbers differ by no more than a stated tolerance or the difference is explained, and a 16x synthetic replay runs in CI.

### Task 1.12 Live labelling workflow
- During a replay, uncertain verdicts, abstentions and Tier 2 flags enter the review queue as they happen, sampled by the Task 2.2 rules, and annotators label them while the stream continues. The web app announces new items over the live feed.
- A label that confirms or denies a link becomes a reviewed link. Nightly consolidation applies it and the log records it. Labels never write into the gallery directly.
- Acceptance: an item appears in the review queue within 10 seconds of its verdict, the annotator's decision appears in the log, My work counts update without a reload, and replay from the log reproduces the same state.

### Task 2.10 Module 2 repair
Measured state on 7 October 2026 (`results/module2_campus.json`, CHIRLA cam01 to cam03, three day site, Market-1501 appearance model, thresholds calibrated on day 1): MTMC IDF1 0.625, wrong id rate 0.365, cross day consistency 0.20, live accuracy 0.42. On 600 CHIRLA cross camera pairs the CLIP-ReID model abstains on 17.8 percent and is right on 79.3 percent of the pairs it commits to. Module 2 is the weakest module. The causes, in order of weight:
1. The real CLIP-ReID appearance bundle is not yet promoted on the site, so site numbers still come from the Market-1501 model.
2. The gait channel is `HeuristicGait` (body proportions and stride), which depends on viewpoint and is weak on real footage. SkeletonGait is not yet exported. The January demo claims about gait are true only on the synthetic site.
3. Clothing change across days fails, which is the main reason cross day consistency is 0.20.
4. Nothing handles concealing garments (Task 2.12).
5. Nothing uses who a person usually walks with (Task 2.11).

Work:
- Promote the CLIP-ReID bundle (Task 1.2), recalibrate on day 1 only, and report every number by camera and by stratum.
- Export SkeletonGait from OpenGait as a `reid/gait` bundle tagged `research` and check the keypoint shift between RTMPose and the data it was trained on. Report the gait channel alone (rank 1 and mAP on CHIRLA cross camera) and fused. Routing weights come from calibration, not from hand set values. If gait does not help on the clothes changed subset, report that as a negative result and keep the heuristic as the fallback.
- Acceptance: a table of appearance only, gait only and fused, per stratum, on the held out split from Task 1.11, with no number reported from a stand-in model.

Silhouette experiment (see `docs/SILHOUETTE.md`). Skeleton gait comes first because RTMPose already runs. After the skeleton result is in, measure whether a silhouette channel adds anything, using the same held out split and the same strata:
- Arms: skeleton gait alone, silhouette gait alone (a GaitBase style model on masks from a segmentation model), both fused, and appearance with each. Silhouettes are cut on stored tracklets of flagged people only, offline, never per frame in the live path.
- Strata: same day, cross day, clothes changed, and the concealing garment tag of Task 2.12. Report rank 1 and mAP on public CHIRLA cross camera, and the share of queries where the channel abstains.
- Pass rule, written before any run: the silhouette arm is adopted only if the fused result beats skeleton fusion by at least 3 points rank 1 on the clothes changed stratum with no loss on the concealing garment stratum. Otherwise report it as a negative result.
- Both OpenGait derived models are tagged `research`; the product build refuses them.

### Task 2.11 Companion prior (co-occurrence over days)
The current assignment uses co-occurrence only as a constraint: two tracklets in the same frame cannot be one person. This task adds the positive side. If person A has walked with B on three days and with C on three other days, and on day 7 the person beside a recognised A cannot be recognised because of viewpoint, clothing or blur, then B and C are likelier candidates than anyone else.
- Record companion edges. Two identities are companions when their tracklets overlap on one camera and their boxes stay close, with similar speed and heading, for at least a set number of seconds. Store counts per pair: distinct days, total seconds, last seen, with decay.
- At matching time, for a tracklet X that is ambiguous and walks with a reliably identified anchor A, add a bounded bonus to the candidates that are A's companions. The bonus is capped at one calibrated step. It applies only to ambiguous tracklets, never overrides a confident appearance or gait mismatch, and never creates an identity on its own. A verdict that depends on the prior is marked `companion_supported` with a lower reliability, and the log records the anchor and the edge strength.
- Guard against false edges: a queue, a lift or a class change makes strangers co-occur once. Require at least two distinct days before an edge counts, and decay old edges.
- A configuration switch turns the prior off, for ablation.
- Privacy: a companion edge is an inferred association between pseudonyms. It is used only inside matching, is never shown to an operator as a statement about a relationship, and is never used to infer intent. It is retained no longer than the identities it links. The team and supervisor must agree before it runs on campus data (Section 10).
- Evaluation suite `companion_prior`: add a synthetic scenario to the demo with the exact case above (A with B for three days, A with C for three days, day 7 with the companion unrecognisable by occlusion, view or blur), and run it on CHIRLA where companions can be found. Report identities recovered on ambiguous tracklets, abstentions converted, and the wrong id rate. The gate fails if the wrong id rate rises beyond a stated tolerance.

### Task 2.12 Concealing garment tag and periodic analysis
Performance on people in concealing garments is a project objective, so it is measured on a schedule, not once.
- The rule in Section 2 stays: `concealing_attire` is an evaluation stratum derived from `coverage_level`, and code that makes a decision must not read it. The tag therefore lives in a separate analysis document per tracklet (`concealing`: true, false or unknown, with its source), not in fields the decision code reads. A test scans decision code for it.
- Sources of the tag: annotators' `coverage_level` labels (gold) and a proposed value from the local vision model for unlabelled tracklets, marked as a proposal. Analysis uses labelled or high confidence tags and reports the share that is unknown.
- A periodic job runs every 30 minutes of site time (`analysis.interval_minutes: 30`, in the live runtime or the scheduler). For each stratum it computes tracklet count, abstention rate, ambiguous rate, known and unknown share, mean reliability, new provisional ids per hour, and, where gold exists (the hidden audit sample and reviewed items), accuracy and wrong id rate. It compares concealing with open attire with confidence intervals, writes an `analysis_report` document, logs an event, and an admin page shows the trend.
- The report names the weakest channel per stratum, which becomes the input to Task 2.10 and the improvement plan.
- No public dataset has full face and body concealment (Section 3, Task 1.9). Add a controlled stress test that masks the face and hair region of open attire images and reports how much each channel degrades, and state this limit in every report.
- Acceptance: the job runs on schedule during a replay, a test with synthetic tagged data shows different abstention rates by stratum, and the decision code scan passes.

### Task 1.13 Campus video run, 7 to 60 minutes (done)
One command takes a video of 7 to 60 minutes (and later a folder of them) through the whole system: index, pre-screen, frame sampling, perception, Module 2, annotation engine, review queue, then the evaluation and live replay of the same material.
- `parallax campus run --video <path>` (or `--index`): never extracts every frame to disk. Frames are decoded as a stream and sampled at the site's rate, with a per stage progress line, a resume file so a stopped run continues, and a disk budget check before it starts. The footage root stays read only.
- Stages run on CPU when no GPU is present and say how long they will take before they start (measured frames per second per stage on this machine, not guessed). A 60 minute video at 5 sampled frames per second is 18,000 frames.
- Campus data never leaves the lab network. Training on the result waits for an annotated dataset release id and runs on the lab workstation only.
- Acceptance: a 10 minute public video runs end to end and resumes after a forced stop, with a timing table per stage; the same command accepts a campus site file.

### Task 1.14 Train the proposers on public splits
The annotation models are zero-shot today. Where public data has ground truth, split it by identity (or by scene for anomalies) into train and test, fine-tune the proposer on the train split (LoRA, on Kaggle), and score its proposals on the test split against ground truth. Report zero-shot against fine-tuned on the same test split, and then the gap on campus labels once annotators have produced some (research question RQ2). Never train on a test split, and never train on campus data off the lab workstation.

### Task 2.14 Real models by default (done)
Stand-ins (histogram appearance, heuristic gait, motion detection, scripted planner, template descriptions, ground truth boxes on CHIRLA) must not run silently. Add a `strict_models` setting, on by default for any site that is not the synthetic demo: if a real model is missing, the run stops with a message that says which model and how to get it. When a stand-in is allowed, every output and the web app say so. Install and use the real CPU capable models here (rtmlib person detector and RTMPose, the promoted appearance bundle) and run the heavy ones (RF-DETR, Qwen3-VL, InternVL, Grounded SAM 2) on Kaggle for public data and on the lab workstation for campus data.

### Task 2.13 Simple review screen (done)
One list of choices: the labels, then Not sure. The proposal is highlighted. Up, Down and Enter do everything, the mouse does the same with a click, Tab moves between buttons, Left and Right step through footage, Space plays. A decision opens the next item at once, with an Undo last button.

### Task 2.15 Timetable linked to cameras (done)
- A timetable CSV and a camera to room CSV give the class in front of each camera at the footage time. The live wall shows the session and filters by room kind and section. `/api/timetable` answers what is on now, what was on at a moment, and which cameras and dated windows belong to a section or course. The loader ignores and reports columns that could hold names.
- Acceptance: tests in `tests/test_timetable.py`.

### Task 2.16 Ground truth sampling plan (done)
- `parallax data sample` writes a seeded plan of windows: tier A whole classes plus the corridor and entrances around them, tier B short windows across every camera, weekday and hour, tier C a window around each machine alarm plus matched quiet windows. A window is a reference, never a copy of footage.
- Acceptance: same seed gives the same plan, tier B stays within budget and never overlaps tier A, an output path inside the footage root is refused. Tests in `tests/test_sampling.py`.

### Task 2.17 Section prior and ground truth labelling (not started)
- Section membership as a confidence on a pseudonymous id, built from presence in timetabled classes, used as a re-identification prior, with a mapping slot for roll numbers that stays on the lab machine. Annotation guidelines and CVAT label configs per label type, pilot, double annotation with Cohen's kappa, and a frozen versioned release of the first two weeks.
- Needs the real timetable, the supervisor's agreement on section grouping, and annotators.

## 5. Phase 3: swap test and full evaluation (target: 30 December to 19 January)

### Task 3.1 Swap test
- Run the same command on CHIRLA and on a second public dataset configured only through a site file and a mapping file. Zero code changes between runs.
- Acceptance: a script `scripts/swap_test.sh` runs both, compares the code diff (must be empty) and writes a readiness report for each site.

### Task 3.2 Readiness report per site
- A report that states for each site: data coverage, label counts per class, calibration status, which suites can run, and which claims the data cannot support.

### Task 3.3 One command evaluation
- `parallax eval run --all` runs every suite, and `parallax demo run` runs the January demo script from the plan: live wall, an anomaly, a fall alert within five seconds, an uncertain case to the agent with citations, an insufficient evidence case, a cross camera query, a text query with a checked report, replay, and a tamper check that fails verification.
- Acceptance: all suites green, replay exact, tamper check fails as expected.

## 6. Phase 4: campus run

- Point `parallax data index` at the campus footage root in read only mode and build the index, pre-screen and review queue.
- Calibrate Module 2 on day one footage only. Hold out later days for tests.
- Training on campus data starts only from an annotated dataset release id, on the lab workstation.
- Acceptance: the original folder snapshot is unchanged after every command, and the readiness report for the campus site is produced.

## 7. UI and UX decisions

### Principles
- It should look like an operations desk, not a demo. Flat surfaces, thin rules, dense readable tables, restrained colour.
- No gradients, glow, glass effects, large rounded corners, emoji or decorative illustrations.
- Colour carries status and severity only, and always with a word or shape beside it.
- Labels are plain and exact. A verdict states what it rests on.

### Design tokens
Create `frontend/src/theme/tokens.ts` and `frontend/src/theme/themes.css`. No component names a colour directly. Components use only semantic tokens.

Semantic tokens: `surface`, `surface-raised`, `rule`, `text`, `text-muted`, `accent`, `accent-text`, `focus`, `severity-low`, `severity-medium`, `severity-high`, `status-ok`, `status-warn`, `status-error`.

Theme `parchment` (default, day, palette 2):

| Token | Value |
| --- | --- |
| surface | `#F4EEE2` |
| surface-raised | `#FBF7EE` |
| rule | `#D5CCBB` |
| text | `#2A2622` |
| text-muted | `#6B665D` |
| accent | `#6E1F2E` |
| accent-text | `#FBF7EE` |
| secondary (sage grey) | `#8C9A8E` |
| focus | `#6E1F2E` |

Theme `midnight` (night, palette 3):

| Token | Value |
| --- | --- |
| surface | `#0F1829` |
| surface-raised | `#17233A` |
| rule | `#2B3A57` |
| text | `#EDE6D6` |
| text-muted | `#A5A9B4` |
| accent | `#C99A4E` |
| accent-text | `#0F1829` |
| focus | `#E0B56A` |

Theme `ink` (presentation, palette 1):

| Token | Value |
| --- | --- |
| surface | `#F3EBDC` |
| surface-raised | `#FBF5E8` |
| rule | `#CFC4AE` |
| text | `#15120F` |
| text-muted | `#5E574D` |
| accent | `#C2571A` |
| accent-text | `#FBF5E8` |
| focus | `#C2571A` |

These hex values are starting points. Run a contrast check script `scripts/check_contrast.py` that fails the build if any text and surface pair is below 4.5 to 1, or any severity pair is below 3 to 1 against its surface. Severity tokens are chosen per theme to pass.

A theme switch in the top bar stores the choice in local storage and falls back to `parchment`. The three themes are the deliverable of the palette decision. Confirm the default with the team before release.

### Type
- Page titles: Source Serif 4. Interface text: IBM Plex Sans. Ids, hashes, timestamps: IBM Plex Mono. All open licence, self hosted from the app, no external font requests.
- Base size 15 px, line height 1.5, tabular numerals in tables, scale 12, 13, 15, 18, 22, 28.

### Layout
- Left rail with six destinations: Live, Cases, Search, People, Activity, Admin.
- Top bar: site selector, camera filter, theme switch, signed in role and name.
- Main area: list on the left, detail pane on the right. Sticky table headers. Nothing important only on hover.
- Spacing scale 4, 8, 12, 16, 24, 32. Corners 4 px. Borders 1 px. No shadows except for menus.

### Screens
- Live wall: tiles with camera names, blurred by default, a status strip for frame rate and queue depth.
- Cases and case view: verdict, severity, one sentence reason, cited evidence in order, original and enhanced frames side by side, correction controls on the same screen.
- Search: one natural language box, time and place filters, results list, abstention shown plainly with the reason.
- People: outfit profiles, sightings by camera, verdict with its evidence channels.
- Activity: summaries per camera and window, per person entries, frame viewer that logs each view.
- Annotation review: item on the left, proposal with the agent's written reason on the right, keys A accept, E edit, R reject, N next, visible counter for time spent, no gold marker.
- Coverage: camera by hour grid from the footage index, with unseen areas stated.
- Admin: registry, training, evaluation, users and policies, system health.

### Behaviour
- Faces blurred in every thumbnail. Unblurring requires a reason and is logged.
- Person searches and image queries require a reason, are rate limited, and appear in a weekly administrator report.
- Accessibility: contrast at least 4.5 to 1, full keyboard use, visible focus ring, text scales to 200 percent, severity never by colour alone.
- Every screen has written empty, loading and error states. Error text says what to do next.
- Operator test: five tasks timed with three team members and two outside people, errors recorded, and the results saved in `docs/UX_TEST.md`.

## 8. Deployment

- Target: the lab workstation with Docker Compose. Services: API, PostgreSQL with pgvector, Redis, Nginx, CVAT, MLflow, Prometheus, Grafana, scheduler.
- GPU services use the NVIDIA container runtime. Pin the container images.
- Storage: footage root mounted read only into every container. A separate work volume holds proxies, caches, the database and snapshots.
- Backups: nightly database snapshot to the work volume. One command to restore. The footage itself cannot be backed up until storage exists, so the read only rules stay in force.
- CI: GitHub Actions on synthetic video, CPU only, with no campus data.
- Capacity benchmark by 13 November: replay CHIRLA and Avenue as many synthetic cameras and record sustained frames per second per camera count.
- Monitoring: Prometheus metrics on `/metrics`, Grafana dashboards for frame rate, latency, queue depth and model version.

## 9. Order of work for Claude Code

Do Phase 0 tasks in order. Phase 1 tasks 1.1, 1.3, 1.6, 1.7, 1.8, 1.9 and 1.10 need no trained bundle and can start immediately (1.8 needs the VRAM figure to fix model sizes). Task 1.7 builds the engine and Task 2.3 builds the review screen it depends on for human steps, so build the endpoints in 2.3 against the simulated annotator from 1.6 first, then the views. Task 0.6 comes before any task that adds a component. Tasks 1.2, 1.4 and 1.5 depend on Kaggle runs the team performs. Phase 2 tasks 2.1 to 2.3 and 2.6 to 2.9 can proceed in parallel with Phase 1. Tasks 1.11 and 1.12 (live replay and live labelling) come right after 1.1, because every later number should be reported both in batch and live. Task 2.10 depends on 1.2. Tasks 2.11 and 2.12 need the replay harness and the synthetic scenario first. Keep each task in its own commit with its acceptance test.

## 10. Open items for the team, not for Claude Code to decide

- Split by day or by person for campus evaluation.
- Ethics amendment: staged events, annotators, volunteer identity matching, the Islamic institute and minors.
- Team and supervisor agreement on the research and product licence tag, which replaces the earlier Apache or MIT only decision.
- Whether CVAT's free edition supports the tracking auto annotation needed in Task 1.10, and the outcome of the Label Studio trial.
- Choice of annotators for the study, how many, and the ethics wording for annotator timing data.
- Supervisor agreement on the concealing attire rule wording.
- Team and supervisor agreement on the companion prior (Task 2.11), because it links pseudonyms by who they walk with.
- GPU model and VRAM from `nvidia-smi`.
- Confirmation of the default theme.
