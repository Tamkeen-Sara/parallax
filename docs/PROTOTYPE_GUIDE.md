# Parallax prototype guide

What the prototype is, how to use every screen, how the backend works, which models it runs, how
a new notebook plugs in, and what the current footage can and cannot demonstrate. Commands and
troubleshooting are in [OPERATING.md](OPERATING.md); Module 2 details in [MODULE2.md](MODULE2.md).

## 1. What Parallax is

Parallax watches several campus cameras and answers three questions for an operator:

1. **Who is this?** Module 2 (re-identification) gives every person a pseudonymous id (P1, P2,
   ...) that should stay the same across cameras and days.
2. **Is something wrong?** Module 1 (anomaly detection) flags events such as a fall or an
   abandoned bag, with cheap checks on every frame and a trained model on flagged moments only.
3. **Where is the person described as ...?** Module 3 (person search) finds people from a text
   description such as "man in a black jacket with a backpack".

An agent (Tier 3) investigates uncertain alerts and operator questions by calling the three
modules as tools, and must cite verified evidence for every sentence it writes.

## 2. Running it

```powershell
.\.venv\Scripts\parallax serve --site configs/sites/campus.yaml      # http://localhost:8000
.\.venv\Scripts\parallax serve                                       # synthetic demo site
```

Two sites ship: `demo` (synthetic, 3 cameras, 2 days, about 1.5 minutes, contains a fall and an
abandoned bag) and `campus` (real footage over 3 days, about 2.3 hours):

| Camera | Place (zone) | Footage | Shows |
|---|---|---|---|
| cam01 to cam03 | Office | CHIRLA, overlapping views, ground-truth boxes and identities | Re-ID across cameras and days, search |
| cam04 | Walkway | CUHK Avenue test clips | Re-ID and search on strangers |
| cam05 | Common room (home) | Le2i Home_01, six videos with a real fall each, two per day, rooms no fall model trained on | Falls through the whole cascade, plus Re-ID and search |

## 3. The web application, tab by tab

The header shows the site, how long the pipeline has run, the footage clock (the time in the
recording being replayed), and whether the pipeline and the live feed are running.

| Tab | What it shows | How to use it |
|---|---|---|
| **Live wall** | One tile per camera with a box and id on every tracked person, the people currently in view, and the alert queue. A `?` next to an id means it is tentative; it becomes final when the person leaves that camera. "..." means the system has not decided yet. | Watch the feed. Click an id to open that person. Click an alert to open the event and its case. |
| **Cases** | Every investigation the agent opened: one per escalated alert, plus one per question asked in Ask. The list shows verdict, severity and model. | Open a case to read it (below). |
| **Case page** | Verdict and timing; the **explanation**, where every sentence carries citations (C1, C2, ...); **guardrail notes** (budget reached, fallback model used); the **evidence board**, one row per claim with its source module, confidence, status (verified or candidate) and evidence images; background claims the explanation did not use, folded away; **Replay from log** (re-runs the case from the event log and checks the verdict is identical); **Correct this verdict** (operator feedback, logged). | Click a citation to jump to its claim. Click **Watch clip** to see the footage with boxes and ids; for an event, the involved person is boxed in red with the event name while it happens. |
| **Ask** | A free question to the agent about what is already stored, for example "Where did P2 go?" or "Who was near cam01 at 11:20?". | Type a question; it opens a case like any other. |
| **Search** | Module 3: ranks people by a text description, grouped by identity, with their sightings. | Describe clothing and carried items. Click a result to open the person. |
| **People** | Every identity with thumbnail, number of sightings, cameras and days. | Open a person to see their trajectory across cameras and days, with clips. |
| **Activity log** | One summary per camera per minute ("4 people passed: P1, P3, ..."), whether or not anything happened, with hashes so later edits are detectable. | Audit trail of who was where. |
| **Model registry** | Every model bundle by module and component, with version, status (staged or production), metrics and gate result. | **Run gate** on a staged version evaluates it and promotes it only if it passes. |
| **Evaluation** | Evaluation runs and their metrics against pass marks. | **Run an evaluation**: tick suites or run all; the report opens when it finishes. |
| **System** | Frames per second per camera, latency per stage, queue length, API cost, event log integrity. | Health check during a demo. |

## 4. How the backend works

### 4.1 The spine

Everything shares four services, built once per site from the site file (`configs/sites/*.yaml`):

| Service | What it does |
|---|---|
| **Store** (SQLite) | Documents (tracklets, identities, events, cases, activity, evaluation runs), embedding vectors, and evidence files (thumbnails, clips). |
| **Event log** | Append-only JSON lines, each record hashing the previous one, so any later edit breaks the chain. Every model decision, agent prompt and response, operator action and promotion is written here. Replay and audit read from it. |
| **Registry** | Model bundles under `artifacts/`, one production version per component. Modules load whatever is production. |
| **Bus** | In-process publish and subscribe; the web socket forwards it to the browser (tracks, alerts, metrics). |

### 4.2 Four pipelines on the spine

```mermaid
flowchart LR
  D[Data pipeline<br/>footage to frozen dataset release] --> T[Training pipeline<br/>Kaggle notebooks to bundles]
  T --> R[(Registry)]
  R --> E[Evaluation pipeline<br/>suites and gate]
  E -->|promote on pass| R
  R --> L[Live pipeline<br/>cameras to alerts and cases]
  L --> S[(Store and event log)]
  S --> E
```

- **Data pipeline** (`parallax data ...`): turns raw footage into a versioned dataset release with
  frozen splits and reviewed labels.
- **Training pipeline** (`parallax train ...`): packages the code as a wheel, pushes a notebook to
  Kaggle, waits, downloads the result and imports it as a staged bundle. Teammates' notebooks end
  with an export cell that writes the same bundle format.
- **Evaluation pipeline** (`parallax eval ...` or the Evaluation tab): suites in `configs/suites`
  score a bundle; the **gate** promotes a staged version only if every gating suite passes with no
  regression against production.
- **Live pipeline** (`parallax serve`): runs the cameras, below.

### 4.3 The live pipeline, frame by frame

```mermaid
flowchart TD
  F[Camera or recording] --> P[Perception: detector, ByteTrack tracker, RTMPose keypoints<br/>or replay of a GPU-computed cache]
  P --> M2[Module 2: tracklets, appearance and gait embeddings,<br/>gallery match, live labels]
  P --> T1[Module 1 Tier 1: cheap rules on every frame<br/>fall geometry, abandoned object]
  T1 -->|flag| T2[Tier 2: trained specialist bundle on the flagged window]
  T2 -->|confirmed or uncertain| T3[Tier 3: agent case]
  M2 --> M3[Module 3: index each closed tracklet for text search]
  T3 -->|tools| M2
  T3 -->|tools| M3
  T3 -->|tools| T2
  M2 --> A[Activity log]
  T3 --> W[Cases, alerts, web app]
```

1. **Perception.** A detector finds people and carried objects, ByteTrack links them into
   per-camera tracks, and RTMPose estimates 17 keypoints per person. On a laptop these run too
   slowly for real footage, so the campus site replays a **perception cache** computed once on a
   Kaggle GPU (boxes, keypoints, appearance embeddings); everything after perception runs live.
2. **Module 2, re-identification.** Each track becomes a **tracklet** (one stay of one person in
   one camera; long stays are cut into 40 s chunks so seated people still get an id). The
   tracklet's appearance embedding is matched against the **gallery** of known identities;
   tracklets that close together are assigned jointly (Hungarian algorithm), so two people seen at
   once never get the same id. Verdicts: **known** (an existing id), **unknown** (a new id), or
   **ambiguous** (no id; the candidates are kept for the agent). While a person is still in view,
   a tentative **live label** is shown. Thresholds are calibrated per site on day 1.
3. **Module 1, the cascade.** Tier 1 checks every frame cheaply (a fast drop from upright to
   lying; a carried object left still while its owner walked away). A Tier 1 flag schedules a
   Tier 2 second look with the trained model on that window only. A confident Tier 2 result
   becomes an alert; an uncertain one goes to Tier 3.
4. **Module 3, search.** Every closed tracklet is embedded with the image tower of the search
   model and stored with its global id. A text query is embedded with the text tower and ranked
   against them.
5. **Tier 3, the agent.** A reasoning model (Groq `openai/gpt-oss-120b`, fallback
   `qwen/qwen3.8-27b`) reads the case as text and calls tools: Module 1 (what is it, how urgent),
   Module 2 (who is it, where else, who was near), Module 3 (search). Every tool result lands on
   the **evidence board** as claims. Code, not the model, enforces the rules: round, time and cost
   budgets; a harm Tier 2 confirmed is never downgraded; a sentence that cites no verified claim
   is removed; frames never leave the machine (the external model sees text only). Every step is
   logged, so a case replays exactly.

## 5. Models in use

| Component | Model | Trained on | Licence | Status and key numbers |
|---|---|---|---|---|
| Person detector | Ground-truth boxes on CHIRLA and the demo; motion detector on Avenue (RF-DETR cache being built) | | RF-DETR Apache-2.0 | Avenue boxes are poor until the RF-DETR cache lands |
| Tracker | ByteTrack | | MIT | |
| Pose | RTMPose-m (rtmlib, ONNX) | COCO | Apache-2.0 | Used by Module 1 falls and gait |
| Module 2 appearance | CLIP-ReID ViT-B/16, fine-tuned | Market-1501 | Research data | Market rank-1 0.939, mAP 0.878; CHIRLA long-term rank-1 0.49. Staged, used through the cache |
| Module 2 appearance (alternative) | Same, clothing-change training | Market-1501, Celeb-reID, PRCC | Research data | Celeb-reID rank-1 0.656; worse on campus (IDF1 0.44 vs 0.50), not used |
| Module 2 gait | Heuristic gait features; SkeletonGait tried | | SkeletonGait academic-only | Gait hurt on CHIRLA (EER 0.29), so its weight is low |
| Module 1 fall | Gradient boosting on RTMPose window features (`pose-window-v3`) | Le2i Coffee rooms + UR Fall | Research data | Production. Unseen rooms: precision 1.00, recall 0.65, 0 false alarms |
| Module 1 abandoned object | Track rule (no weights) | | | Needs real object detections |
| Module 3 search | CLIP ViT-B/32 fine-tuned (Furqan) | RSTPReid | Research data | Production, gate passed: recall@1 0.48, recall@10 0.84 |
| Agent | `openai/gpt-oss-120b` on Groq, fallback `qwen/qwen3.8-27b` | | API | Free keys rotated |

## 6. Plug and play: replacing a module's model

Every model reaches the system as a **bundle**: a zip with `manifest.json` (module, component,
framework, input and output names, preprocessing), the weights, `calibration.json` (thresholds)
and `eval.json` (metrics). The runtime reads the manifest and loads whatever the registry marks
production, so:

- **A retrained or improved model of the same kind** (new appearance model, new fall classifier,
  new search model) needs no code change: run the notebook with its export cell, `parallax bundle
  import`, run the gate (Model registry tab), done. A fall model brings its own feature code as
  `features.py` inside the bundle, so a changed feature recipe also needs no code change.
- **A new kind of model** (for example Sana's aggression head, which needs SigLIP 2 snippets) needs
  a small runtime adapter once; after that, its retrains plug in the same way.
- Today's adapters: `reid/appearance` (any ONNX image embedder), `reid/gait`, `anomaly/fall`
  (scikit-learn or ONNX on pose windows), `search/text_image` (ONNX image and text towers with a
  tokenizer). Declared in the contract but without a runtime yet: `anomaly/aggression`,
  `anomaly/unusual_motion`.

## 7. Does the current footage show every module?

**Now yes, with cam05.** The rest of this section explains why it was added. CHIRLA is a re-identification dataset: office workers walking and sitting, with identity
labels, and no anomalies at all (no falls, no fights, no abandoned bags). CUHK Avenue (cam04) has
labelled anomalies (running, throwing objects, walking the wrong way, loitering), but none of them
is a fall, and the Module 1 runtime has no detector for those kinds yet (`unusual_motion` has no
runtime). So on the campus site:

| Module | Visible on the campus feed? |
|---|---|
| Module 2 re-identification | Yes, on CHIRLA cam01 to cam03 (ground-truth boxes) |
| Module 1 anomalies | On cam05: 5 of the 6 falls are flagged and confirmed by the fall model (replayed from the cache). CHIRLA has none; Avenue anomalies are not covered |
| Module 3 search | Yes, on every identified person |
| Agent | Yes, on questions; on alerts only when an alert occurs |

To show all modules on one live feed, the options are:

1. **Add fall footage as a camera** (done, `scripts/le2i_camera.py`): six Le2i Home_01 videos
   as cam05, so real falls happen during the demo and travel the whole cascade. Honest because
   those rooms are held out of every fall model's training.
2. **Integrate Avenue anomalies**: add a runtime for Sana's Avenue normality memory
   (`unusual_motion`) so running and throwing on cam04 raise alerts.
3. **Integrate aggression**: the v1 notebook export cell produces the bundle; the runtime adapter
   is about half a day; the model is weak (40 percent recall on 64x64 frames).

The synthetic demo site already shows everything (identities across cameras and days, a fall and
an abandoned bag, cases, search) but it is synthetic.

## 8. Module 2: what current research does, and where Parallax differs

Recent long-term and clothing-change re-identification work (2024 to 2026) and multi-camera
tracking systems agree on four points:

1. **Train on the target domain.** CHIRLA (Scientific Data, 2025) ships official training and test
   splits for its reappearance, long-term, multi-camera and multi-camera long-term scenarios. A
   model trained only on Market-1501 (outdoor, full-body pedestrians) meets seated, partial,
   overhead office crops it never saw. Parallax's appearance model has this gap; the measured
   symptom is that crops under 120 pixels tall match the same person at 0.43 against 0.72 for large
   crops.
2. **Decide globally, not one tracklet at a time.** Winning multi-camera people tracking systems
   (AI City Challenge) cluster all tracklets across cameras under spatio-temporal constraints
   (anchor-guided clustering, then iterative re-assignment), and use camera geometry where views
   overlap. Parallax decides each tracklet once, online, when it closes, and never revisits it.
3. **Use clothing-invariant cues.** Clothing-change methods add body shape, head, skeleton
   dynamics or text-guided disentanglement of identity from clothing (for example DIFFER, CVPR
   2025; skeleton-dynamics GCNs, 2025). Parallax's second channel is a heuristic gait signature
   that hurt on CHIRLA.
4. **Weight evidence by quality.** Quality-aware matching (QA-ReID, 2026) down-weights poor views.
   Parallax records crop quality per tracklet but does not use it in matching.

Status of the plan below (measured on the 3-day campus replay, MTMC IDF1):

| Step | Result |
|---|---|
| B, offline consolidation every 5 minutes of footage | Adopted: IDF1 0.50 to 0.63, wrong id rate 0.38 to 0.36, correct on-screen id 0.35 to 0.42. On the synthetic demo it costs one wrong merge (IDF1 0.869 to 0.857), so it is on for the campus site only |
| C, quality filtering inside consolidation | Not adopted: unstable across thresholds (0.50, 0.54, 0.65) |
| A, CHIRLA fine-tune | Training on Kaggle: Market-1501 plus 11,778 crops of 18 people from CHIRLA sequences 001, 020, 025, 026 (never the campus sequences) |
| D, skeleton channel | Not started; needs keypoint sequences for training |
| Zones (`reid.zones`, `zone_transit_seconds`) | Adopted as a constraint; on its own it removed few office and walkway mix-ups, because the walkway clips are hours away from most office sightings |

The plan, in order of expected gain per effort:

| Step | What | Why | Effort |
|---|---|---|---|
| A | Fine-tune the appearance model on CHIRLA's official training split (multi-camera and long-term subsets), evaluate on its test split and on the campus site | Closes the domain gap; the official protocol, so the result is reportable | One Kaggle run plus a new cache |
| B | Offline consolidation: every few minutes, re-cluster the stored tracklets of the day with cannot-link constraints (seen at the same time on cameras that do not overlap, zone transit) and must-link constraints (chunks of one stay), then relabel history | Repairs splits after the fact; People, Ask and trajectories improve; live labels stay online | About a day of code |
| C | Quality-weighted aggregation of outfits and tracklets | Poor views stop pulling profiles apart | Small |
| D | A clothing-invariant channel (skeleton dynamics from RTMPose keypoints) | Cross-day matching | Research effort; only after A to C |

Sources: [CHIRLA](https://arxiv.org/abs/2502.06681), [CHIRLA benchmark code](https://github.com/bdager/CHIRLA),
[DIFFER, CVPR 2025](https://openaccess.thecvf.com/content/CVPR2025/papers/Liang_DIFFER_Disentangling_Identity_Features_via_Semantic_Cues_for_Clothes-Changing_Person_CVPR_2025_paper.pdf),
[skeleton dynamics for clothes-changing Re-ID](https://arxiv.org/pdf/2503.10759),
[QA-ReID](https://arxiv.org/pdf/2601.19133),
[anchor-guided clustering for multi-camera people tracking](https://arxiv.org/pdf/2304.09471).

## 9. Known limitations

- **Module 2 on real office footage**: IDF1 0.50 on the 3-day campus site; about 40 percent of
  person time has no confirmed id, and the same person can get different ids on different cameras
  even in the same clothes. The measured cause is crop quality: small and partial crops (seated
  people, desks) match the same person poorly. Decision-rule tweaks did not fix it; the next step
  is a stronger representation, see the Module 2 plan.
- **Across days** (clothing changes) matching is weak (cross-day consistency about 0.1 to 0.3).
- **Avenue (cam04)** uses a motion detector until the RF-DETR cache is in place, so its ids are
  unreliable; its people also never appear in CHIRLA, but nothing tells the system that unless the
  site declares the zones (`reid.zones`).
- **Free Groq keys** rate-limit under a burst of cases; cases then fall back to the second model or
  run out of time.
