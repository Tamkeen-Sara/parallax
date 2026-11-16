# Parallax: the complete project guide

Status as of 16 November 2026. This guide explains Parallax from the beginning, as a teacher would explain it
to a student who has never seen the project. It covers the problem, the solution, every component, what has been
built and how, what is left and how it will be done, how the system is deployed, and what we learned this week
about the class timetable, section grouping and manual ground truth.

How to use this guide. It is a study and orientation document for the team, the supervisors and anyone who joins the
project. It is written in our own words and is not meant to be pasted into the thesis, because the final year
project report must stay under 10 percent on similarity and AI checks. Use it to understand the project, then write
the report from your own notes and your own results.

The guide is long on purpose. Part 1 to 3 give the ideas. Part 4 to 8 describe the system. Part 9 to 11 describe
data, training and evaluation. Part 12 is this week's work. Part 13 and 14 cover deployment, security and ethics.
Part 15 and 16 give the honest status and the plan for what is left. Part 17 is a quick reference.

Where a number appears, the guide says which dataset and which model produced it. A number from synthetic or
scripted runs is never a result. This rule comes from the project itself and the guide follows it.

## Part 1. The problem

### 1.1 What campus security looks like today

Most university campuses in Pakistan already have cameras. The cameras record all day, but the work of watching
them falls on a small security team. A guard cannot give real attention to dozens of screens at once, so the screens
mostly show nothing of interest and the eyes drift. When something does happen, such as a student falling in a
corridor, two people fighting, or a bag left behind, it is often noticed late or not at all.

The second problem comes after an incident. Suppose a bag was left near the library and security wants to know who
left it and where that person went next. Today someone has to open recordings from several cameras and scroll
through hours of video. Finding one person across five cameras and two days can take an afternoon.

### 1.2 Why the tools that exist do not solve it

There are commercial video analytics products and there is a lot of research, but both have limits for our setting.

First, the tools are separate. One tool detects incidents, another recognises that the same person appears on two
cameras, a third lets staff search footage by typing a description. Each has its own models and its own idea of what
happened, so an alert does not lead anywhere. An operator who sees "fight detected" still has to work out by hand who
was involved and where they went.

Second, the models are trained on Western footage. Public datasets are recorded in different clothing, lighting and
camera angles from a Pakistani campus. Published work on modest attire reports that a strong re-identification
model drops from about 89.7 to 51.6 mAP on people in modest clothing. Our campus has that condition every day. Words
such as shalwar kameez, dupatta and abaya rarely appear in the text that search models learned from.

Third, the tools rarely explain themselves. A commercial platform may say "threat detected" without showing the
evidence in a form the customer can check. If a model reasons through a hosted API, the decision cannot be reproduced
later because the model behind the API may change without notice.

Fourth, privacy. Footage of students is sensitive. Sending frames to a cloud service is not acceptable for the data
we hold, and Pakistan has no enacted data protection law yet, so we design to stricter standards ourselves.

### 1.3 The problem statement in one paragraph

Campus security depends on manual monitoring, which misses incidents, responds late and makes investigations slow.
Existing automated tools work in isolation, are trained on footage unlike ours and do not show the evidence behind
their decisions. There is no integrated, locally trained, privacy preserving system that detects incidents, follows
people across cameras and days without using faces, lets staff search in plain language and explains every
conclusion in a way an operator can verify.

### 1.4 The three research questions

A final year project needs questions that can be answered with measurements. Ours are these.

RQ1 asks whether an automated, agentic pipeline that combines anomaly detection, long-term person
re-identification and natural-language search improves campus security compared with manual CCTV monitoring.

RQ2 asks how large the gap is between models trained on public, largely Western data and our campus conditions,
and how much of that gap local fine-tuning closes. The conditions include dense crowds, modest and concealing
attire, low light and local clothing words.

RQ3 asks whether a reasoning agent that coordinates the modules can give verdicts whose explanations rest on
verified evidence, can abstain when evidence is thin, and can be reconstructed exactly from a log afterwards.

Every part of the project exists to answer one of these. If a feature does not help answer a question or make the
product usable, it is a candidate to cut.

## Part 2. The proposed solution

### 2.1 The idea in plain words

Parallax is a platform that watches many cameras, notices things that need attention, follows people across cameras
and days without recognising faces, answers questions typed in ordinary language, and keeps a record that can be
replayed exactly. It runs entirely on a workstation in the lab. No footage, crop, embedding or case text leaves the
lab network.

Think of it as a very organised security desk made of software. Cheap checkers look at every frame. When one of them
is suspicious, a specialist takes a second look. When even the specialist is unsure, or when a person asks a
question, a reasoning assistant investigates by asking the specialists for facts, writes down what it learns, and
only states conclusions that it can back with evidence.

### 2.2 Two layers: the research core and the product shell

The project has one research core and a product shell around it.

The research core is RQ3 together with the cross-site questions of RQ2. The question is how a deployed system can
build and update an explicit idea of what is normal for each camera, and use it to reason under a real time and cost
budget, with every verdict resting on verified evidence and able to say "I do not know".

The product shell is everything that makes the core usable: re-identification, person search, the activity log,
alerts and the web application. Each is measured honestly, but we do not present each one as a separate scientific
novelty. The new contributions we claim are the integration of the modules under one agent and the Pakistani
multi-camera dataset with its gap study.

### 2.3 What makes it ours

Two real sites, SEECS and an Islamic institute held out for transfer, give a true cross-site test that few student
projects can run. Local clothing vocabulary and conditions are part of the study. The agent's sentences must cite
verified evidence, and its decisions replay from a hash-chained log. Everything runs inside the lab network.

### 2.4 The fixed rules

These rules are not negotiable and the code enforces them where it can.

The campus footage folder is read only. It is the only copy and there is no backup, so no script may write, move,
rename or delete anything inside it. Every tool that reads it refuses to write an output inside it, and the data
tools take a snapshot of the folder before and after a run and report any difference.

Campus data never leaves the lab. No frame, crop or text derived from campus footage goes to a cloud model or a
general API. Kaggle and Hugging Face are used only for public datasets and public model files. Campus data trains
only on the lab workstation. A site file declares whether its data is `campus` or `public`, and on a campus site
the agent refuses every model server outside the lab network.

No face recognition, no names. People are only ever pseudonymous ids such as P17. The system does not infer emotion
or intent. Pseudonymous is not anonymous: embeddings can still single a person out, so they are treated as
biometric data and protected by access control.

No datasets, footage of real people, model weights, evidence crops or API keys are ever committed to git.

No number is reported without saying which component produced it. Scripted planner output, synthetic footage
numbers and stand-in model numbers are never results.

Every model, tool and dataset carries a licence tag, either `product` (permissive such as Apache, MIT or BSD) or
`research` (academic only, non-commercial, GPL or AGPL). The research build, which the final year project uses, may
load anything whose terms allow research use. The product build loads only `product` components and refuses a
`research` bundle at load time. This keeps a path open to turn the platform into a product later by swapping a few
components.

## Part 3. Ideas you need before the details

This part explains the building blocks in simple terms. If you already know them, skim. If you do not, read it
carefully because everything later relies on it.

### 3.1 Detection, tracking and pose

A detector looks at one image and draws a box around every person. We use RF-DETR. A tracker links boxes across
frames so that the person in box A in frame 10 is recognised as the same person in frame 11. We use ByteTrack.
Pose estimation finds 17 body points on each person (shoulders, elbows, knees and so on), which gives a skeleton. We
use RTMPose. A tracker works inside one camera only. When someone walks out of one camera and into another, the
tracker starts a new track. Linking those is the job of re-identification.

### 3.2 Embeddings

A neural network can turn an image of a person into a list of numbers, called an embedding or vector. The network is
trained so that two images of the same person give vectors that are close together and images of different people
give vectors that are far apart. Comparing two people then becomes comparing two lists of numbers. We use embeddings
for appearance, for gait and for text-to-person search.

### 3.3 Re-identification and the open set problem

Re-identification, or re-ID, answers "is this person the same one I saw earlier?" Ours is long-term, meaning across
days when clothes may change, and open-set, meaning the person may never have been seen before. A closed-set system
always picks the nearest known identity, which is wrong for a stranger. Ours returns one of three verdicts: known
(matches an existing pseudonymous id), unknown (a new person, enrolled with a new id), or ambiguous (the evidence is
too weak to decide). Saying ambiguous is called abstention, and it is a feature. A wrong confident answer is worse
than an honest "I am not sure".

### 3.4 Gait

Gait is how a person walks. Because it does not depend on clothing, it is a second, independent source of evidence
when appearance fails, for example after a change of outfit. We use SkeletonGait on the pose skeletons. It needs a
person to be walking for a number of consecutive frames at a decent frame rate, so it is not always usable.

### 3.5 Anomaly detection and "normal"

Anomaly detection means finding events that are unusual. Two ideas are used. One models what is normal and flags
whatever does not fit, which needs no labelled anomalies and works for unknown kinds of event. The other recognises
known harms such as a fight or a fall directly. Our platform keeps both: a per-camera model of normal, and
specialist detectors for known harms. What counts as unusual depends on the place. Running is normal on a sports
field and unusual in a corridor, so some anomaly classes are "scene dependent" and are judged against the camera's
own idea of normal.

### 3.6 Weak signals versus labels

A model learns from labelled examples. A label is a human-checked fact, for example "this box contains a person" or
"these two images show the same person". Labels are expensive because people have to make them. A large part of
this project is about getting enough trustworthy labels without wasting people's time.

### 3.7 Vision-language models and language models

A vision-language model (VLM) can look at an image and describe it in words. We use Qwen3-VL-2B, a small open model,
running on the lab network, to look at frames and to propose descriptions. A language model (LLM) reasons over text.
Our reasoning agent is a Qwen3 model running locally. It never sees raw footage. It sees text descriptions and the
results of tool calls.

### 3.8 An agent

An agent is a language model placed in a loop. It looks at a case, decides which tool to call (for example "who is
this person, where else were they seen"), reads the answer, writes what it learned to a shared notebook (our
evidence board), and repeats until it has enough evidence or runs out of budget. Because the agent decides what to ask,
it can handle cases that no fixed script anticipated. Because we constrain it in code, it cannot do certain things
whatever it "wants": it cannot downgrade a confirmed harm, it cannot state a sentence without a verified citation,
and it must stay inside its budget.

### 3.9 Hash chains and replay

A hash is a short fingerprint of some data. In a hash chain every record includes the fingerprint of the record before
it, so changing any old record breaks every fingerprint after it. Our event log is such a chain. Because the log stores
every prompt, response, tool call and model version, any past verdict can be reconstructed from the log instead of
by asking the model again. This is what "replay" means, and it matters because language models are not exactly
repeatable. Replay comes from the log, not from model determinism.

### 3.10 Ground truth and agreement

Ground truth is an answer key made by people. We compare system outputs with it to measure accuracy. For ground
truth to be believable, two people labelling the same item should usually agree. Cohen's kappa measures agreement
beyond chance: 1 means perfect agreement and 0 means no better than guessing. We report kappa instead of simple
percent agreement because percent agreement looks good when one answer is very common.

### 3.11 Domain shift

A model trained in one setting often performs worse in another. That drop is called domain shift. RQ2 is exactly a
study of domain shift from public Western datasets to our campuses, and of how much local fine-tuning repairs it.

### 3.12 Bundles

Every model enters the platform as a bundle: a folder holding a manifest (what it is, who made it, its licence), the
weights, an evaluation file and a calibration file. A bundle is imported, validated, tested against gate suites and
then promoted to production. The live system loads whichever bundle is promoted. This is what lets someone train a
model on Kaggle and have it appear in the platform without editing code, and it is why we never copy weights into the
code folder by hand.

## Part 4. The architecture: four pipelines and one spine

### 4.1 The picture

Parallax is built from four automated pipelines that never call each other. They meet only through a shared spine
made of three things: the shared store (a database), the hash-chained event log, and the registry of modules and
model bundles.

```mermaid
flowchart LR
  P1[P1 Data pipeline: footage to a frozen labelled release] --> P2[P2 Training pipeline: release to a promoted bundle]
  P2 --> S[(Spine: store, event log, bundle registry)]
  S --> P3[P3 Live pipeline: cameras to verdicts and alerts]
  P3 --> S
  P3 -->|operator corrections| P1
  S --> P4[P4 Evaluation: suites, reports, monitors]
  P4 --> S
```

Why this shape. When three people work in parallel, the biggest danger is two people needing the same file on the same
day. If the pipelines only talk through versioned artifacts and the store, each person can work on their own pipeline
and agree only on the contracts between them. The contracts are written down in `docs/CONTRACTS.md`. Changing a contract is
a deliberate act that updates every side in the same commit.

Each pipeline has a job and a home in the code.

| Pipeline | Job | Where in the code |
|---|---|---|
| P1 Data | Ingest footage, index it, sample it, propose labels, review, freeze a release | `parallax/pipelines/data/`, `parallax/pipelines/annotation/` |
| P2 Training | Train on Kaggle (public data) or on the workstation (campus data), export a bundle | `parallax/pipelines/training/`, `notebooks/kaggle/` |
| P3 Live | Perception, the three modules, the cascade, the agent, the activity log, the API | `parallax/live/`, `parallax/perception/`, `parallax/modules/`, `parallax/orchestrator/` |
| P4 Evaluation | Run suites with pass marks, produce reports and metrics | `parallax/pipelines/evaluation/`, `configs/suites/` |

### 4.2 The three tiers of the live pipeline

Running the strongest model on every frame of every camera would be far too expensive. The cascade solves this by
spending effort only where it is needed.

Tier 1 runs on every sampled frame, about five frames per second per camera. It is cheap and it only flags. It runs the
anomaly checks, a rule that notices objects left behind, the re-identification links, the search vectors and the
activity log.

Tier 2 runs only on clips that Tier 1 flagged. Specialist models ask what the event is, how urgent it is and who is
involved. If Tier 2 is confident the event is a harm, such as a fall, the operator gets an alert at once, with no language
model in the path, so the alert never waits on the reasoning model. If it is clearly normal, the case is closed and
logged.

Tier 3 is the reasoning agent. It runs only for uncertain cases and for questions typed by an operator.

```mermaid
flowchart TD
  C[Camera frames] --> T1[Tier 1: flag on every frame]
  T1 -->|quiet| L[Logged, no alert]
  T1 -->|flagged| T2[Tier 2: specialist second look]
  T2 -->|confident harm| A[Alert to operator at once]
  T2 -->|clearly normal| L
  T2 -->|uncertain| T3[Tier 3: reasoning agent]
  Q[Operator question] --> T3
  T3 --> V[Verdict with cited evidence, or insufficient evidence]
```

### 4.3 Identifiers that tie everything together

A tracklet is one person followed inside one camera, for example one walk across one corridor. Its id is
`camera:local_track:start_frame`. Every module writes its facts about a tracklet keyed by this id, which is how
different modules can talk about the same person without calling each other. A person across cameras and days is a
pseudonymous id such as P17. A clip is never copied. It is a reference `(video_id, start_s, end_s)` into a video, and
pixels are written to the work area only when a stage truly needs them.

### 4.4 Where the code lives

`parallax/core/` holds the spine: schemas, the store, the hash-chained log, the bundle registry, the message bus, the
footage guard, the licence register, the label schema, the strict-models check and the new timetable module.
`parallax/perception/` holds detection, tracking and pose. `parallax/modules/` holds the three analysis modules.
`parallax/live/` holds the live runtime and the activity log. `parallax/orchestrator/` holds the agent. `parallax/api/`
holds the web API. `frontend/` holds the web app. `configs/` holds site files, annotation task specs, label mappings,
evaluation suites and training configs. `scripts/` holds helpers. `docs/` holds the documents. The root `CLAUDE.md`
lists the fixed decisions and is read first in every coding session.

## Part 5. Perception: the layer every module shares

### 5.1 Run once, share with everyone

Detection, pose, tracking and embeddings are computed once per frame and shared. Adding a module therefore never adds a
second detector. The chosen models are RF-DETR for detection, RTMPose for pose, ByteTrack for tracking and SigLIP 2
for general embeddings. They were chosen partly for permissive licences, because the platform is meant to be able to
become a product. This is why RF-DETR was preferred over YOLO models released under the AGPL licence. RF-DETR is
Apache 2.0 for its Nano to Large checkpoints, but its XL and 2XL checkpoints fall under a separate licence, so the chosen
checkpoint and its licence are recorded in the bundle manifest.

### 5.2 What is real and what is a stand-in

To keep the platform runnable before every real model existed, the code has stand-ins. Each is replaced by registering a
bundle or changing a config value, with no code change elsewhere. For perception the stand-ins are a "sidecar" detector
that reads ground-truth boxes from the synthetic demo, and a "motion" detector that uses background subtraction. The
motion detector works without weights but is poor in crowds. On real footage the real detector and pose model must be
used.

### 5.3 Strict real-models mode

A stand-in is dangerous if it runs silently, because its numbers could be mistaken for results. We added strict mode
(`parallax/core/strict.py`). For any site whose name does not begin with "demo", the platform refuses to start if a
stand-in would run, unless the site file lists it on purpose in `allow_standins`. Every allowed stand-in is reported by
the health endpoint and shown as a banner to operators. This turns "we forgot to switch the real model on" from a silent
error into a loud one.

### 5.4 Reading real campus video

The real campus footage is not tidy. The audit found three recorders with three different naming styles, 697 files whose
names are counters and not times, a full disk, and corridor cameras where motion alone prunes very little. So the system
does not trust file names for time. A footage index (`parallax data index`) records, for each video, its camera, true
start time, where that time came from (file name, container tag, order or manual), duration and a per-camera clock
offset. Everything else, including the sampling plan described in Part 12, is built on that index.

For a single video, `parallax campus run` processes it in resumable windows. It first writes a plan with a disk check
and a time estimate, then runs each window as a full pass, and records measured seconds per frame so later estimates are
honest. It can be stopped and resumed without redoing finished windows.

## Part 6. The three analysis modules

### 6.1 Module 1: anomaly detection

Purpose. Notice incidents such as falls, fights, abandoned objects, loitering, climbing, running and crowd surges, and
say how urgent they are.

Design. Level 1 runs always and has two questions. The first asks whether movement is unusual for this place, using an
attribute-based method after Reiss and Hoshen that describes each object by its velocity, pose and appearance and scores
how unlikely it is given normal examples. It needs no anomaly labels and can say which attribute was unusual. The second
asks whether the clip looks like a known harm, using a head in the style of VadCLIP trained from video-level labels. A
simple rule over tracks flags an object left behind when its owner walks away and stays away. Level 2 says what the
event is, and Level 3 says how urgent it is. Events that fit no known class are kept as unknown, grouped with a
clustering method (HDBSCAN) and shown to an operator, who can name a cluster so it becomes a new category. The platform
never forces an unknown event into a known class.

Falls are handled separately because a fall is defined by how the body moves over time. A classifier works on windows of
pose features. The bundle in production is `fall-pose-window-v3`, trained in a Kaggle notebook on Le2i and UR Fall
videos. Its manifest records a cross-validated video F1 of about 0.90, and the held-out Le2i Home rooms comparison is in
`results/module1_fall.json`. Because UR Fall is part of this model's training data, the honest check for a new room is the
held-out comparison, not the in-sample figure.

State. The runtime, the fall bundle and the abandoned-object rule exist. The aggression (fight) branch has not been ported
into the runtime yet, and the Module 1 export cells for the full set of bundles are Sana's next task. The per-camera model of
normal needs normal campus footage to be fitted per camera, which is campus-stage work.

### 6.2 Module 2: long-term re-identification

Purpose. Keep one pseudonymous id per person across non-overlapping cameras and across days, and abstain when the evidence
is weak.

How it works, step by step.

First, a purity check. A tracker sometimes switches from one person to another when two people cross. The purity check
detects this and splits the track, so one tracklet never mixes two people.

Second, adaptive best crops. Instead of embedding every frame, the module picks the best crops, taking more only when the
frames differ, which saves computation and improves quality.

Third, two independent channels. Appearance uses the CLIP-ReID recipe on CLIP ViT-B/16. Gait uses SkeletonGait on the pose
keypoints and only runs on walking segments that are long and clear enough. Because the channels use different evidence,
one can carry the match when the other fails.

Fourth, per-camera normalisation. Different cameras have different colour and lighting, which biases embeddings. A
per-camera correction, calibrated on day one of a site only, removes much of that bias without retraining. Later days are held out
for testing.

Fifth, reliability routing. Readable cues such as visibility, walking length and clothing coverage decide how much to
trust each channel for this particular match. The router can abstain.

Sixth, joint assignment. Everyone in view is assigned together with the Hungarian algorithm, with a constraint that two
people seen at the same time can never share an id. This is much better in crowds than matching people one by one.

Seventh, the verdict: known, unknown (a provisional new id is enrolled and later merged if evidence shows it was a
known person) or ambiguous. Identity profiles are bounded: each person keeps up to K outfits, near-duplicates are merged
and the least used are evicted, so memory stays small even with thousands of people.

A companion prior (people who walk together tend to appear together over days) is built and tested but needs supervisor
agreement because it links pseudonyms by who they walk with. The section prior described in Part 12 is the same kind of
idea with a stronger source.

Concealing garments. A coverage tag marks people in concealing attire. It is only an evaluation stratum: it lets us report
error rates per group. The rule is that it may change how much each evidence channel is trusted, but it must never change
whether a person is searched, alerted on or excluded. Tests scan the decision code for this word and fail if it appears
there. The wording of this rule still needs supervisor agreement.

Models in production. The appearance bundle `clip-reid-vitb16` (version 2026.11.10-181557) scored rank-1 0.9397 and mAP
0.8743 on Market-1501 in its own `eval.json`, evaluated on all 3,368 queries. That is a short-term public benchmark, so it
says the training worked, not that campus performance is good. The gait bundle `skeletongait-grew` is the SkeletonGait checkpoint
trained on the GREW dataset without fine-tuning (its manifest says `fine_tuned: false`), tagged `research` because
OpenGait allows academic use only. A re-embedding of the public CHIRLA cache with the clean appearance model was started on
Kaggle and was still unconfirmed when this guide was written.

### 6.3 Module 3: person search

Purpose. Let an operator type something like "a man in a grey shalwar kameez with a black backpack near the library after
2 pm" and get ranked, cited sightings.

How it works. During normal running, the store keeps for each tracklet a search vector and attribute tags such as clothing
colour and type. When a question arrives, the system parses time, place and attributes, filters by time and place first
(which is cheap and removes most candidates), ranks the remaining people by text-to-person similarity, links their
sightings across cameras using the Module 2 ids, drafts a report, and then runs a claim check that removes any sentence
that no stored sighting supports. The report also says which areas no camera could see.

The matcher in production is `clip-vitb16-rstpreid-v2`, CLIP ViT-B/16 fine-tuned on the RSTPReid training split (all 37,010
caption pairs) for 15 epochs with a symmetric contrastive loss that masks same-person pairs, AdamW at learning rate 1e-5
with warm-up and cosine decay, in fp16. On the RSTPReid test split its `eval.json` records rank-1 0.576, rank-5 0.8105 and
rank-10 0.8865. The same architecture with no fine-tuning (zero-shot) scored rank-1 0.137, so fine-tuning is clearly
doing the work. The file also records a stricter exact-image scoring in which the fine-tuned model scores rank-1 0.258
against 0.044 zero-shot. Version 1 of this matcher used a smaller backbone and reached rank-1 about 0.48. These are public
data numbers. They show that the recipe works. They are not campus results, and local clothing words such as dupatta and
abaya still need campus descriptions to learn from.

Two extras exist. Image search lets an operator pick a person image and find where else they appear. It masks any face
before embedding, requires a reason and a time window, logs every query, and returns ranked sightings with abstention.
There is no face recognition path. An optional vision re-rank asks the local VLM to compare masked crops with the query
text. It checks that the model host is inside the lab network, and if the model fails the failure is reported, not hidden.

Guards. The search layer must refuse queries that use protected attributes (religion, ethnicity, sect, gender,
body-covering terms) as filters. Clothing colour and garment type stay allowed. Head-covering words stay neutral clothing
descriptors with no religious label.

### 6.4 The activity log

Every camera has a summary every five minutes, plus one entry per person who passed, each linked to the frame that shows
them. Summaries come from templates, not a language model, and each summary holds one hash of its detail entries and is
itself chained into the event log. About 4,600 summaries a day for 16 cameras do not need a model. Full video is kept seven
days. Because the log is a movement record of every person, viewing it is restricted by role and every view is logged.

## Part 7. The reasoning agent

### 7.1 What it is

The agent is the orchestrator that handles Tier 3. It is a genuinely reasoning model, a Qwen3-family model served locally
through an OpenAI-compatible server (for example llama.cpp, Ollama or vLLM) on the lab network. It is text only. When it
needs to look at a frame it calls Qwen3-VL-2B as a tool, and the answer comes back as text. This was decided on 28 October
2026: an earlier idea of using a hosted API model was dropped because campus data may not leave the lab. A hosted model
(Anthropic or Groq clients) remains in the code only as an optional experiment on public data. It is off by default and refused
on any campus site.

### 7.2 The loop

A case opens as a text file with the camera, time, scores and specialist findings. The agent reasons about what it knows and
what is missing, chooses a tool, and calls it. The tools are typed functions: what is it and how urgent (Module 1), who is
it and where else (Module 2), find by description (Module 3), who passed here (the activity log), and look at frames
(Qwen3-VL-2B). Each answer is written to the evidence board. The loop stops when there is enough evidence or the budget is
spent. Playbooks exist, but they are guidance the agent may follow or adapt. They are never executed as code, and how often
the agent departs from them is something we can measure.

### 7.3 The evidence board

Each claim on the board keeps its source, a confidence and its evidence ids. A claim is marked verified only if it comes
directly from stored data or if two independent sources agree. This idea extends the evidence registry of AgenticVAU.

### 7.4 Guardrails in code

The model proposes and the code decides. Three guardrails are enforced outside the model. A round, time and cost budget stops
runaway loops. A harm that has been confirmed is never downgraded, no matter what the agent says. Every sentence of a final
explanation must cite verified evidence from the board, and a sentence without a verified citation is removed. Frames never leave the lab
network. If the model cannot be reached, the case closes through the guardrails with a note "no reasoning model reachable",
which must never be counted as an agent result.

### 7.5 Outcomes

The agent may return normal, abnormal with a severity, insufficient evidence (sent to a person), unknown kind (kept for an operator to name), or an answer with a
cited report. Abstention is a first-class verdict with its own queue filter and a line saying what would resolve it.

### 7.6 Replay and the log

Every prompt, response, tool call and model version is appended to the hash-chained event log. To replay a case, the
system reconstructs the verdict from the log. Language models are not exactly repeatable and hosted models change without notice, so
replay comes from the log and not from running the model again. A tamper check alters one entry and shows that
verification fails.

### 7.7 The scripted planner

When no model is reachable, a scripted planner runs the loop so the platform stays demonstrable. Every case it produces is
labelled `scripted-offline-planner`. It is a baseline, not the agent, and its output must never be reported as agent results.

### 7.8 Honest status and limits

The loop, board, guardrails and replay are built and tested. What is not yet measured is how good a local model is. The plan's
test is a golden set of 150 cases, scoring schema-valid tool calls (target at least 95 percent) and evidential soundness
(target at least 0.90). This week we tried a first comparison on four stored campus events between the local qwen3-4b model
and the scripted planner. It was invalid: the model, running on a CPU, hit the 900 second timeout on every case, so all four
cases were closed by the guardrails alone. Only the scripted baseline numbers exist, and those are not agent results. A fair
comparison needs the lab GPU. Also note what citation checking does and does not prove: the code verifies that every
sentence cites a stored item and that the claim matches the stored payload, but it does not verify that the claim is true,
and injected text in a scene could itself become cited evidence. The red team in April measures exactly this, and the
thesis should state the limit plainly.

## Part 8. The web application and the API

### 8.1 Stack and idea

The backend is FastAPI with REST endpoints and a WebSocket for live updates. The web app is React and TypeScript built with
Vite and served by the same server. The design goal is an operations desk, not a demo: quiet paper-like surfaces, thin rules,
dense readable tables, and colour that only carries status or severity, always with a word or shape beside it. Three themes
exist (parchment by day, midnight for control rooms, ink for slides), all driven by one tokens file, so no other file
names a colour.

### 8.2 Screens

The left rail has Live, Cases, Search, People, Activity and Admin, plus Review for annotators. The live wall shows camera tiles
with a frame rate, blurred by default, and plays a stored evidence clip on a loop when a feed is not running. The alert
queue has one row per case. The case view shows the verdict, the one-sentence reason, cited evidence and correction
controls on the same screen. Search takes a plain sentence with time and place filters and shows abstention plainly. The
People page shows identity, outfit profiles and sightings. The Activity page shows summaries, per-person entries and a frame viewer that logs
every view. Admin holds the registry, training, evaluation, users, policies and system health. A stand-in banner appears
for operators whenever a stand-in model is in use.

### 8.3 Accounts and access

Roles today are admin, operator and annotator, with sign up that waits for administrator approval, a lockout after ten failed
attempts, password reset through an administrator, and optional Google sign in restricted to allowed email domains. Sessions
use a cookie named per site, because browsers share cookies across ports on one host, which once broke the live feed
when several servers ran together. The WebSocket also accepts a token. Every sign in, view, correction and acknowledgement is
logged. The prototype plan calls for a further investigator role and a mandatory case reference and reason before any person
search. That is on the security list in Part 13.

### 8.4 Alerts

Alerts carry only the type, severity, place, time and a link that needs sign in. They never carry faces or footage.
The plan is to send them through Firebase Cloud Messaging web push, with acknowledgements written to the event log. Push
delivery itself is Furqan's task and has not been completed.

## Part 9. Data and annotation

### 9.1 The campus footage we hold

About two weeks of private footage arrived in November: 10 cameras, 17 to 30 September 2026, 2,235 videos, 846.9
camera-hours and 1,147 GB. It is the only copy. There is no backup, the disk is full and there was no workstation GPU
when the audit was done. Cameras F01 to F07 are classroom cameras 1 to 7. F08 and F09 are described as outside views and F10 as a
ground floor camera that appears to record on motion only, which the recorder administrator must confirm. Camera views do
not overlap.

Rules for this footage, all enforced in code. Every tool opens it read only. Scripts refuse an output folder inside the
footage folder, using a guard (`FootageGuard`) that every reader shares. Audit and data scripts snapshot the tree (relative
path, size, modification time) before and after a run and report any difference. The folder should also have deny-write rights
set with `icacls`. Nothing makes copies of clips: the data pipeline stores references and writes proxies only to the work area. Retention
and cache jobs run on the work area only and reject any path under the footage root, and a test proves it. Analysts do not
view faces. Metadata and keyframe statistics come first.

One practical note from this week: the guard treats the folder of a source video as read only. When we tried to run a
test with a video placed inside our work folder, the tool correctly refused. Keep source videos in a different folder from the
work area.

### 9.2 Public data and the rehearsal idea

The platform is first finished on public data so that, when campus labels arrive, the only change is which data it points at.
This is the swap test. CHIRLA, a multi-camera office dataset with ground-truth identities across months, is the main
rehearsal site. Avenue is the walkway camera for anomalies. Le2i and UR Fall train and test falls. Market-1501 then Celeb-reID
train appearance. RSTPReid trains text search. IUST_PersonReId tests modest attire. PRCC, LTCC, DeepChange and CSCC test clothing change. Each
dataset has a mapping file into the shared label schema, so combining datasets never needs code changes in a module. Splits are
made per dataset and never mixed across train and test sources.

What the rehearsal cannot prove. It cannot show how models behave on campus lighting, camera angles, crowd density or attire. Those
results come only from campus data. Public numbers are never reported as campus results. No public dataset specifically has
full face and body concealment, so that stratum can only come from campus footage plus a controlled masking stress test, and every
attire report says so.

### 9.3 The label schema

Labels are fixed in a schema (`parallax/core/labels.py`, described in `docs/LABELS.md`) before any labelling, and every
dataset release pins a schema version, currently 0.1. The label types are person box, track, pose (17 COCO keypoints), object
(bag, backpack, suitcase, box, laptop, bicycle or other), anomaly, identity, identity pair, tracklet purity, attributes,
description and search query.

Every label carries a type, the schema version, a source that points to its pixels (a video id, clip id, tracklet id or dataset
item, plus a frame or time range) and who or what produced it. A label that cannot be traced to its pixels can be neither
audited nor trained on.

Anomaly classes in version 0.1 are fall, fight, abandoned object, loitering, climbing or trespass, running, crowd gathering or surge,
and unknown. A reviewed range may also be `normal`, and these negatives matter: they are what false alarm rates and the per-camera
model of normal are measured on. Severity uses low, medium and high because people agree poorly on finer grades. The live system
uses five levels and they are compared through a fixed mapping.

Clothing attributes use closed menus: upper and lower colour, upper and lower garment type, outer layer, head covering, carried item
and coverage level (open, partial or full). Coverage level produces the concealing-attire evaluation stratum described earlier.

### 9.4 The annotation engine: machines propose, people decide

The central design choice is an asymmetry. What is in the frame (boxes, masks, tracks, poses) can be produced automatically and
audited by sampling, because whether a box holds a person is not a matter of judgement. Whether an event is anomalous, and how
serious, depends on the scene and on context only a person has. So every anomaly label is decided by a person, and the agent never
finalises one.

The pipeline follows the structure of the MAVEN paper. Each clip gets a three-level description that is merged into one intermediate
Event Record, and every label is derived from that record. Each label task is a small YAML spec in `configs/annotation/tasks/`
that names the unit, the proposer, the judge, the routing and the quality metrics, so adding a module's labels needs no new code.

Four stages.

1. Automated perception labels: Grounded SAM 2 or RF-DETR for boxes and masks, ByteTrack for tracks and RTMPose for poses.
2. Proposal agents, one per label type, each writing a short reason with its proposal. Identity pairs are proposed by Module 2, and clothing
   attributes, event clips and descriptions by Qwen3-VL-2B running locally.
3. Human verification. Boxes and tracks are corrected in CVAT. Identity pairs, attributes, event clips and descriptions are reviewed in our
   own review screen. A routing policy sends every anomaly label to a person.
4. Measurement: accuracy against a gold set, Cohen's kappa between annotators, how often the agent's proposal was accepted, edited or rejected,
   and an error taxonomy.

A judge model from a different family than the proposer, plus rule checks, may auto-accept a label type only if its false-accept rate on
public data is below a threshold fixed in advance. Anomaly labels never auto-accept. The measured judge on identity pairs, scored on Kaggle, had
agreement 0.72 and a false-accept rate of 0.48, so auto-accept stays switched off. A refinement loop groups errors into categories and proposes prompt
changes to a person. Changes are never applied unattended.

The review queue (the funnel). Not every clip can be reviewed, so the queue is sampled. 40 percent is chosen by model uncertainty, 30 percent by
diversity across camera and hour, 20 percent where the model and Tier 1 disagree and 10 percent at random. A queue built on uncertainty alone becomes
a confirmation loop that teaches annotators to agree with the model. Five percent of items are hidden gold, items with a known answer that are not
marked as gold, used to audit annotators and to detect rubber-stamping.

First measurement of the engine on public CHIRLA identity pairs (`results/annotation_engine.json`): Module 2 abstained on 17.8 percent of pairs and was right
on 79.3 percent of the pairs it committed to. That is a public-data result.

### 9.5 The review screen and accounts

We built our own review screen for the non-box labels because the annotation study needs things that are easiest to control ourselves: hidden gold with
no marker, per-item timing and randomised study conditions. It has views for identity pairs, attributes, event clips and descriptions, works from the
keyboard alone, blurs faces by default, supports double annotation and adjudication, and has an admin dashboard. A simulated annotator that uses ground
truth to answer the queue lets us test the whole flow and the measures before real people use it. The study compares manual labelling, labelling with
proposals shown, and proposals plus judge. Annotators have their own accounts and role.

### 9.6 CVAT, now verified against a real server

CVAT is a free tool for drawing and correcting boxes on video, with tracking between keyframes. A box editor with interpolation is a large product,
so we use it for geometry and keep decisions in our own screen. The flow is: Stage 1 produces tracks as a MOT file, `cvat-push` writes a reduced-size
proxy clip into the work area and uploads it with the tracks, a person corrects the task in CVAT, and `cvat-pull` reads the corrected tracks back into the
store with their original ids, marking each as unchanged, corrected, new or removed.

Until this week the integration had only run against a mock server. On 16 November we ran it against a real CVAT v2.82.0 and found three mistakes that the mock
had been hiding.

First, the annotation upload must not carry a `filename` query parameter. If it does, CVAT looks for a file sent earlier by its resumable upload and answers
"No such file were uploaded". Second, CVAT calls the video XML format "CVAT 1.1" when importing and "CVAT for video 1.1" when exporting. Third, the export arrives
as a zip, and the track id attribute must be declared per box rather than per track, because CVAT silently drops box-level values of an immutable attribute.
After the fixes we tested on public Avenue footage. With no edit, all 50 tracks of a 20 second clip came back unchanged with their ids. After one box was moved
through the API, 49 were unchanged and 1 was corrected. A box dragged with the mouse in the CVAT web page, driven by a scripted headless browser, gave the same
result. The MOT format on a full 58 second clip returned all 213 tracks unchanged. A 10 minute clip with 2,475 tracks took 3.5 minutes to push and 38 seconds to
pull and every track returned unchanged. The mock server now rejects the same three mistakes, with tests.

What is still untested: a human annotator's full working session in CVAT, and a clip with hundreds of hand corrections. On the development machine, CVAT and the local reasoning model did not fit together in the 7.6 GB Docker memory allowance, so only one of them runs at a time.

### 9.7 What the labelling runs have done so far

A vision labelling run on the one real campus recording used Qwen3-VL-2B on the CPU. It ran several label tasks, but the coverage level and outer layer tasks were skipped in the first run and the run was stopped partway. It is parked until the lab GPU is available. The real campus perception cache was built
without pose, which also needs the GPU.

## Part 10. Training

### 10.1 Two lanes keep the privacy rule true

Public data trains on Kaggle's free GPUs. Campus data trains only on the lab workstation, gated on the release id of an annotated dataset and never on raw footage. The
resulting campus bundle never leaves the lab. Every training run logs its seed, data release id and code commit, and ends with an `eval.json` that the gate suites read.

### 10.2 Bundles in detail

A notebook ends by calling `export_bundle`, which writes a validated zip. On the workstation, `parallax bundle import <zip> --promote` validates the manifest, runs the gate
suites for that module, and promotes the bundle only if every gate suite passes without regression. Modules read the production version through `ctx.bundle_dir(module,
component)`. A manifest without a licence field is rejected at import.

The registry today has these bundles in production.

| Bundle | What it is | Licence tag |
|---|---|---|
| `reid/appearance` | `clip-reid-vitb16`, CLIP ViT-B/16 with the CLIP-ReID recipe, Market-1501 rank-1 0.9397, mAP 0.8743 | research, because Market-1501 is research-use data |
| `reid/gait` | `skeletongait-grew`, SkeletonGait trained on GREW, not fine-tuned | research |
| `anomaly/fall` | `fall-pose-window-v3`, pose-window classifier on Le2i and UR Fall | research |
| `search/text_image` | `clip-vitb16-rstpreid-v2`, RSTPReid test rank-1 0.576 | research |

A consequence worth stating plainly: all four bundles carry a `research` tag, the appearance bundle because Market-1501 is research-use data, the gait bundle because OpenGait is academic use only, and the fall and search bundles because their training sets are research-use. The product build, which loads only `product` components, would refuse every one of them. That is the
design working as intended. The final year project uses the research build. Becoming a product later means replacing these with product-licensed or campus-trained models.

### 10.3 What is still a stand-in

Aggression detection is not ported. The per-camera model of normal needs campus data. Search on campus uses the public-data matcher until local vocabulary is learned. Detection on the
synthetic demo uses ground-truth boxes. The database is SQLite in development. Each stand-in is replaced by registering a bundle or switching a config value.

### 10.4 Lessons from Kaggle runs

Kaggle is free but quirky. The current Kaggle image runs Python 3.13 and lacks the CUDA 12 libraries that onnxruntime-gpu 1.23.2 expects, which makes that package crash with a segmentation fault. Installing
two copies of OpenCV in one environment corrupts memory and also crashes video decoding. The Kaggle command line has a bug with nested paths when uploading a new dataset version, which
we avoid by running it from inside the folder. There is no command line way to cancel a running kernel. We re-embed the CHIRLA cache on the CPU build of onnxruntime, with a
single headless OpenCV, as a child process so a crash prints its own error. The first real run of any recipe is treated as a test of code paths that only ran with a tiny test backbone (CLIP
position grid resize and fp16).

### 10.5 Compute

There is no workstation GPU result recorded yet. The plan assumes a 24 GB card. If it is smaller, the reasoning model drops to an 8B class model so the vision model can stay resident. The vision
model does not stay resident during Tier 3. It runs as a pre-pass on flagged clips so its descriptions are already evidence items before the agent loop starts. Annotation, training, the demo and the soak test
all share one workstation, so they are scheduled in separate windows.

## Part 11. Evaluation

### 11.1 One command, many suites

Every suite is declared as a small YAML file in `configs/suites/`, with datasets, protocol, metrics and pass marks, after the idea of the lm-evaluation-harness. One command, `parallax eval run --all`, runs them all.
Offline evaluation gates every release and runs the research experiments. Live monitoring estimates quality without waiting for labels, from score drift, escalation rates, operator corrections and a small hidden
audit sample, and exposes metrics for Prometheus and dashboards.

### 11.2 Metrics per component

Module 1 uses frame-level AUC, recall and precision at the operating threshold, and false alarms per camera-hour. Module 2 uses rank-1 and mAP, and identity-consistency measures over time: wrong ids,
splits, merges and unknown-person accuracy. Module 3 uses rank-1, mAP and the share of report statements supported by stored records. The orchestrator uses verdict accuracy, insufficient rate, evidential
soundness and replay success. Annotation uses accuracy against gold, kappa, and accept, edit and reject rates. The integrated system is tested on multi-camera scenarios for incident detected, time to alert, correct
cross-camera trace and correct search result.

Error rates are reported at the operating threshold the system really uses, because an aggregate score hides behaviour there.

### 11.3 How each research question is tested

RQ1 is tested at two levels: each module on public benchmarks and on held-out campus footage, then the whole system end to end on scenarios that mirror tasks done by hand today, recording whether each was done
correctly and how long it took. RQ2 compares each module trained only on public data with the same module fine-tuned on campus data, on subsets for crowds, modest and concealing attire, low light and local descriptions,
with the second institution held out. RQ3 checks every explanation sentence against ground truth, compares wrong verdicts with and without abstention, and replays logged verdicts.

### 11.4 Rules for results

Every number states its dataset, split and model. Synthetic and scripted-planner numbers are never presented as results. Campus labels are reported with agreement scores. Staged and unstaged events are
reported separately. A gap study should be decomposed by factor (attire, lighting, crowd density) and use bootstrap confidence intervals, since two sites are a case study and not a general protocol.
The season experiment enrols on September and October and tests on November and December. Whether to split campus evaluation by day (tests drift) or by person (tests identity) is an open decision,
and both are to be reported, day first.

### 11.5 Tests

The repository has a CPU-only test suite that needs no network: 488 Python tests and 13 web tests passed on 16 November. The tests check behaviour, not implementation, so they survive refactors. They include contract
tests between components, a test that retention jobs reject footage paths, a licence test, scans that keep the concealing-attire word out of decision code, and tests for every new feature this week.
A full run takes about 17 minutes, so related tests are run first and the full suite before merging.

## Part 12. This week: timetable, section grouping and manual ground truth

### 12.1 Why this work exists

The supervisor asked for three connected things. First, link a class timetable to the cameras, so the live wall can show which class is in which room at which time, and so people can be searched by class. Second, make
identities section-aware: a person keeps one stable campus-wide id, and the system learns which section they belong to, so when they leave a class we know they are from that section and where they are now. Third, treat the
first two weeks of footage as manually made ground truth covering the labels every module and every new feature needs.

These ideas fit the project well. The timetable gives the system context, which makes anomaly rules and search smarter. The section prior gives re-identification a stronger hint. Manual ground truth is what lets us measure
everything, including RQ2. This section explains what was built, what was decided and what is still to do.

### 12.2 The timetable workbook and the importer

The university timetable is an Excel workbook, "Fall 2026, UG Time Table, w.e.f. 07 Sep 2026". It has one sheet per programme and intake year, 21 sheets in all, plus an audit sheet. Each sheet stacks several section
blocks. A block starts with a header such as "Schedule for 3rd Semester of 2K25-BSCS-A, Fall 2026, (CR-24-Acad Block)" that gives the section (2K25-BSCS-A) and the section's home room. Under the header is a grid of weekdays
by hourly slots. Each cell holds a course name. The room appears in brackets only when the class is held somewhere other than the home room, for example "Data Structures and Algorithms (CR-35-Acad Block)" or a lab such as "(CL-12-Acad Block)".
Cells with no bracket mean the home room. Friday afternoon runs on its own clock, which is given beside the grid. Below the grids is a table of course codes and subjects.

The importer (`parallax/pipelines/data/timetable_import.py`, command `parallax data timetable-import`) works in these steps.

1. It reads each sheet's code table, using only the code and subject columns.
2. It finds each section block from its header, tolerating the several header spellings the workbook uses, and reports any header it cannot understand instead of skipping it silently.
3. For every grid cell that holds a class, it works out the room (the bracket if present, otherwise the home room) and keeps the class only if the room is one of the rooms we have cameras for. The user chose CR-01 to CR-07 in the UG block. All other rooms are skipped and counted.
4. It joins back-to-back slots of the same class into one row, so a three-hour lab is one class from the first slot's start to the last slot's end.
5. It writes a CSV with the columns room, weekday, start, end, section, course code and course title.

Privacy. The workbook's code table also has columns with instructor names and lab engineer names. The importer never reads those columns, and a test proves that a name placed there never reaches the output. Any extra column in a timetable file is ignored and reported, so a
spreadsheet exported with more columns cannot leak names into the platform.

An honest detail. Student advisory sessions appear on the timetable but have no room of their own. Placing them in each section's home room caused double-bookings that the loader's own overlap check caught, so they are left out and counted
(14 of them) unless the cell names a room.

Result for the seven classrooms: 21 sheets read, 52 section blocks, 122 weekly classes in CR1 to CR7 across 17 sections, and no double-booked rooms. Section names keep the workbook's own form, for example 2K26-BSCS-A, where 2K26 is the intake year and BSCS-A
is the programme and section.

### 12.3 Linking the timetable to the cameras

Two small files do the linking. The timetable CSV says which section has which course in which room and when. The room map CSV says which camera watches which room and whether the place is a classroom, corridor or entrance. A third ingredient is a trusted clock. Footage
time must really mean wall-clock time, which is why the project keeps a per-camera clock offset.

The core module (`parallax/core/timetable.py`) is a set of pure functions with no input or output of its own, so it can be tested without a site. A `Slot` is one weekly class. A `Timetable` can answer which session is running in a room at a local time (the end time is exclusive, so a class that ends at 10:00 does not
overlap the next class that starts at 10:00), which session is in front of a camera at a Unix timestamp, which slots match a section, course, room or day, and which dated windows a weekly slot produces over a range of dates. It also checks itself for two sections in one room at the same
time and for rooms on the timetable that no camera covers. The time zone is Asia/Karachi. Windows has no system time zone database, so the `tzdata` package is now a declared dependency, and the slim Docker image needs it too.

API endpoints under `/api/timetable` answer what is on now at every camera, what was on at one camera at a moment, and which cameras and dated windows belong to a section, course, room or day. The camera list now carries each camera's room, kind and current session. On the live wall, each tile shows its
room and the class, for example the section, course code and times, or "No class now" for corridors and entrances, and a filter above the wall can show rooms with a class now, only corridors and entrances, or a chosen section. The session follows the footage clock, so a replay
of Monday 9 a.m. shows that class.

A check on real data. The one footage file on the development machine is camera CR 01 from Thursday 17 September 2026, 08:59:59 to about 09:34. The timetable puts section 2K26-BSCS-A in CR1 for MATH-125 from 09:00 to 09:50 on Thursdays. A class being in session during that clip is consistent with the plan.
We did not open the frame ourselves, because viewing it through an external tool would send campus pixels outside the lab.

Camera naming. The footage index uses codes F01 to F10. The live site file uses ids such as cr01. A separate room map exists for each, because the sampling plan needs index codes and the live wall needs site ids. F01 to F07 are assumed to be CR1 to CR7. Which of F08, F09 and
F10 is the UG corridor and which are the two entrances is still to be confirmed. Those three are left out of the room map instead of being guessed.

### 12.4 Section-aware identities (the section prior)

This is designed and approved but not built yet. It needs the real timetable (now available) and real footage with identities.

The design in plain words. A person's pseudonymous id (P17) stays stable across the whole campus and has nothing to do with where they sit. Section membership is a separate attribute attached to the id, with a confidence. It is learned from presence during
timetabled classes. If P17 stays in the CS-15E classroom for most of that class on several Mondays, the evidence that P17 belongs to that section grows. After a few weeks, "P17 is probably in this section" can be strong. It is a score, not a fact. Visitors, people who skip a
class and people from other sections who sit in are all expected, and some ids will stay unknown.

How it helps. It becomes a prior for re-identification, the same kind of hint as the companion prior. If P17 is probably from a section whose class ends at 9:55 in CR1, and someone walks into the corridor at 9:56, that person is more likely the one who just left that class. The prior may raise
or lower how much the match is trusted. We propose that, like the concealing-attire tag and the companion prior, it only adjusts how much a match is trusted and never decides by itself whether someone is searched or alerted on. That rule needs team and supervisor agreement.

Why an id must not encode a seat. If IDs were assigned by seat position, they would break the moment someone sat somewhere else next week. A separate attribute can be wrong without corrupting the identity.

Decisions recorded on 16 November. Building section guesses is acceptable. Section guesses may appear in exports and reports, tied to pseudonymous ids and never to names. A link from roll numbers to ids is allowed only if attendance records ever arrive, which is not expected, and it would need its own approval. The roll number
slot stays switched off and unused, and roll numbers are kept out of exports by default. The decision is saved in the project memory. Because grouping students by section is sensitive even without names, it should be mentioned in the ethics amendment and to the supervisors.

### 12.5 Ground truth: what it means and how we choose what to label

Ground truth is an answer key made by people, independently of the models. We compare the system with it to measure accuracy, so it must never be used for training. Two weeks of footage from ten cameras is far too much to label completely, so we label a plan, a fixed and reproducible choice of
windows. The plan has three tiers.

Tier A is dense. A few whole timetabled classes are labelled completely, every person and every label type, plus the corridor and entrance cameras for ten minutes before and after, so people can be followed from room to room. The default is six classes, chosen so that
rooms, weekdays and hours are covered before any repeats.

Tier B is sampled. Short windows, five minutes each by default, are spread across every camera, weekday and hour, drawn round robin across cameras until a budget of 240 minutes is spent. They never overlap tier A. This makes the numbers describe the whole timetable, quiet and busy times alike.

Tier C is events. A window of 30 seconds either side of every machine alarm, plus as many randomly chosen quiet windows (where nothing was flagged) so that both misses and false alarms can be counted. The alarms come from a CSV.

The plan is reproducible. The same seed and inputs always give the same plan, so the choice cannot be tuned after seeing results. A window is a reference (video id, start and end seconds), never a copy of pixels. The command `parallax data sample` reads the footage index, the timetable and the room map and writes a CSV. It
refuses an output path inside the footage root and reports gaps, such as cameras with no footage in the index, instead of hiding them. It cannot run on real data until the footage index for the two weeks exists, which must be built where the footage is.

An illustration, not a real output. Suppose the plan picks the 2K26-BSCS-A class in CR1 on the Thursday 17 September 09:00 slot as a tier A window. The plan would list the CR1 camera from 09:00 to 09:50 and the corridor and entrance cameras from 08:50 to 10:00, each pointing at the video that contains that time, with the section and course code attached so annotators and the section prior know which class it is.

### 12.6 Annotation guidelines, label menus and the labelling workflow

A guideline is a short written instruction sheet, one section per label type, so that two people give the same answer. Without it, one annotator boxes a half-hidden person and another skips them, or one writes "blue shirt" and the other "navy top", and every score computed from the labels becomes unreliable. The first
version is `docs/ANNOTATION_GUIDELINES.md`. It sets rules for everyone (lab machine only, no names, describe what you see and not what you think, "unsure" is a valid answer, machine suggestions are only suggestions) and gives rules for eight label types: boxes and tracks, same person across cameras and days, tracklet purity, clothing attributes,
descriptions for search, anomalies, search queries, and session facts.

The CVAT menu (`configs/annotation/cvat/person_track.json`) is generated from the label schema by code, and a test fails if the two ever disagree. It offers a person box with a visibility choice (visible, partly hidden, mostly hidden) and an object box with the object class from the schema. The only free text is the hidden track id.

The workflow.

1. Write the guideline and pilot it. Three people label about 20 windows, we compare answers, rewrite every rule where they disagreed and repeat until main labels agree.
2. Annotate. The machine pre-fills what it can and the person corrects it, which is faster than starting from empty.
3. A second person independently labels at least 10 percent. Agreement is measured with Cohen's kappa, with an aim of 0.7 or more on identity and anomaly labels, and the number is reported whatever it is.
4. A third person, the adjudicator, decides each disagreement.
5. About 5 percent of items are hidden checks with known answers.
6. At the end, the set is frozen with a version id and a hash, and used only to measure.

The label types in the order we would do them: camera to room, timetable and clock check (everyone, one afternoon); person boxes and tracks within one camera (CVAT); same person across cameras and days (the hardest, in the review screen with machine suggestions); pose on sampled frames (CVAT, correcting RTMPose);
clothing and appearance descriptions; anomalies with start, end, class, severity and a reason, plus normal windows; operator-style search queries written by the team with their correct people; session facts such as whether a class was in session and a headcount; section membership for a sample only; and travel times between cameras.
For section membership, the only true answer is attendance records. Without them we can only measure whether the system's section guesses are consistent, not whether they are right.

Annotators. Three accounts are planned for the team members tamkeen, sana and furqan. Roles are not decided yet. Annotation happens only on the lab machine, nobody exports crops, and annotators agree to an access agreement. How many annotators are needed for the timing study has to be fixed with the supervisor before data collection.

Effort. The hours depend on camera count and crowding. A classroom of 50 people takes minutes per frame for boxes and tracks even with pre-fills, which is why tier A is small and why identity labelling is limited to selected people and sessions. The master plan budgets about 120 person-hours of campus annotation by 31 January, with identities first.

### 12.7 Putting it all together

The timetable tells us which class is where and when. The footage index tells us which video holds that time. The sampling plan chooses windows from that. CVAT and the review screen turn the windows into labels. The frozen labels measure every module, the timetable-aware features (session label, class search, section prior)
and the agent's evidence. The section prior then uses the same timetable to improve re-identification. Each step reuses the previous one, which is why the timetable and the index come first.

## Part 13. Deployment, operations and security

### 13.1 Where Parallax runs and why not the cloud

Parallax runs on the lab GPU workstation, in Docker Compose. The target services are FastAPI, PostgreSQL with pgvector, Redis, Nginx serving the built web app, CVAT for annotation, MLflow for runs, and Prometheus and Grafana for monitoring. Cloud is used only for things that carry no footage: GitHub Actions for tests on
synthetic video, private repositories for public-data model artifacts, and Firebase for text alerts.

Why not a managed cloud. Frames and derived data would leave the lab network, which is not acceptable. Bandwidth is also decisive: sixteen 720p streams at about 1.5 Mbps need roughly 24 Mbps of sustained upstream and move about 7.8 TB a month, which is expensive or unavailable on a typical campus uplink and has to survive load-shedding. The plan's cost
comparison (a g6.xlarge instance at about 587 dollars a month against about 120 to 150 dollars a month for an amortised lab workstation) is a hypothesis for a business case, not a quote. A future product could use an edge box or a second GPU node, designed but not built.

### 13.2 What exists today

The platform runs from a Dockerfile that uses a non-root user and a health check, and from three compose files. `docker-compose.yml` runs the platform, chooses the site with `PARALLAX_SITE`, mounts site files read only, and has PostgreSQL with pgvector and Prometheus under profiles that are off by default. `docker-compose.models.yml` runs
the local vision model and the local reasoning model on the CPU. `docker-compose.cvat.yml` includes a pinned CVAT release and was started for real this week. The hardened Dockerfile has not been built into an image yet, because the pull is about a gigabyte of base images. The `running instructions.txt` file in the repository explains how to start each server, which accounts to
create and which stores each site uses.

The core principle is that environments are configuration, not code. A site file (YAML) and `PARALLAX__` environment variables decide everything that differs between development, the lab and a production site. The application code does not branch on environment. Going from free development tiers to a paid production tier is meant to change only values and infrastructure.

### 13.3 Storage and retention

Three different things were once all called storage and cannot all be true at once. The roughly 4 TB dataset ingest is one-off. The seven day retention applies to live video only. The 2 TB drive cannot hold raw copies of either. The plan stores proxy copies at reduced resolution, a seven-day proxy ring at 720p, a 24-hour raw
passthrough ring, dataset proxies at 10 to 15 percent of the original, and annotation frames, for about 1.4 TB hot in total. The originals stay on cold, encrypted, read-only storage as delivered, with a second copy on lab storage, which we should ask the department for. An alarm at 85 percent full shortens proxy retention to five days.

| Data | Retention |
|---|---|
| Raw live video | 7 days rolling |
| Evidence clips on an open case | until the case closes plus 30 days |
| Embeddings and provisional profiles | 30 days from last sighting |
| Activity log | 90 days, holding no crops |
| Hash-chained log | permanent, holding only pseudonymous references and frame pointers |

The chain stores references, not content, so entries never need deleting. Erasure works by deleting the referenced frame while the hashes stay intact. One conflict is resolved in code: Tier 3 cases need their crops and model outputs to outlive the seven day rule, or replay breaks for exactly the cases replay exists to defend, so case-linked evidence follows the
case retention rule. The retention job runs on the work area only and rejects any path under the footage root.

### 13.4 Database

SQLite is the development default. PostgreSQL with pgvector is the production target, chosen over a separate vector database because at the scale of one campus one database for records and vectors is fast enough and avoids keeping two stores in step. Only `Store.search` changes for vector queries. The task (2.4 in the plan) is not done. Its acceptance test is that the
whole suite passes against both SQLite and PostgreSQL and that Compose runs the demo.

### 13.5 Capacity and the shared GPU

The planning figure is 12 cameras per 24 GB GPU at 5 frames per second, until a benchmark replaces it. The benchmark replays CHIRLA and Avenue as N synthetic streams through a media server, runs a 30 minute soak with Tier 3 active and the reasoning model loaded, and takes the largest N that keeps Tier 1 under 200 ms at the 95th percentile with under 1 percent dropped frames,
minus one, measured at 4, 8, 16 and 32 streams with three repeats. If capacity falls below 8, we reduce frame rate or resolution rather than quietly dropping cameras. Perception runs as an always-resident process with a hard memory cap, and the vision model runs as a pre-pass.

### 13.6 Security

The most likely attack is not an outsider. It is an authorised operator using person search to follow someone they know. Natural-language search plus cross-camera linking is a tracking capability, and auditing only catches misuse afterwards, so only friction and review prevent it. That threat drives the controls.

Exists today: roles, approval and lockout, a log of sign ins and views, per-site sessions, the footage guard, the egress check on model hosts, faces blurred by default, strict-models mode, and the licence gate.

Planned for the January core, owned by Furqan: deny-by-default authorisation scoped by site and camera, written once as a dependency and tested (the gate is 25 of 40 authorisation tests passing by 12 January, otherwise everything except the reason field and the audit log slips to April); person search that requires an investigator role and a case reference and reason ("no reason, no search");
an audit log of every view, search and export that admins cannot disable; a deny-list for protected attributes in the query parser with adversarial tests; nginx with TLS and cameras on their own network segment with no internet route; secrets in a file outside git with secret scanning and dependency audits; model files accepted only as safetensors pinned by hash; and
the nightly retention job.

Planned by May: a second approver for cross-day search, a hash-chain verifier with an off-box anchor (publishing the chain head weekly is enough, because a chain stored on the same machine can be rewritten by whoever controls it), disk encryption, a backup and restore drill, and an agent red team of roughly 60 injection cases across four channels.

### 13.7 Monitoring and operations

The metrics endpoint exists. Per-camera frame rate and latency, queue depth, model version, drift indicators and a hidden audit sample are the planned signals. Grafana stays internal because it is AGPL licensed and must not be embedded in a customer product. For managers, five React chart pages over a read-only analytics view (never exposing embeddings, frame paths, crops or agent free text) are
planned, cut to three if they cost more than six person-days. A nightly scheduler runs index refresh, pre-screen, queue build, database snapshot and retention, each logged. One command restores a database snapshot for demos.

### 13.8 Quality gates and how the team works

Work is done in short branches and merged to `main` with merge commits, and `main` is always deployable. Commit messages follow Conventional Commits and no commit message carries a co-author line. A full local test run precedes every merge. The plan asks for continuous integration on hosted runners with linting, type checks, tests,
contract tests, a front-end build and a security scan, with only nightly GPU jobs on a self-hosted runner, because a self-hosted runner open to fork pull requests is a remote code execution risk. Confirm the current state of the hosted pipeline before relying on it.

### 13.9 The demo and the definition of done

The January demo is ten minutes on the workstation with local models only, so a failed network cannot break it: a live pipeline on the demo site, an anomaly flagged by Tier 1 and named by Tier 2, a fall alert reaching a phone in under five seconds with no model in the path, an uncertain case through Tier 3 with cited evidence, a case that ends as insufficient,
a person followed across cameras and days with a known, an unknown and an ambiguous verdict, a text query with a checked report, a replay from the log, a tamper check that fails verification, and the single-command evaluation output. Three-minute recordings of each risky segment are prepared as a fallback. The May defence requires both sites evaluated, dataset version 1 with a datasheet, all
suites green, a 72 hour soak, replay and tamper checks, the red team report, a per-stratum fairness table, a sample evidence export, and a runbook with a clean one-command install.

### 13.10 Turning it into a product later

Because every component has a licence tag, the platform can become a product by swapping the few research components for product-licensed or campus-trained ones. Site calibration is per site, so margins and thresholds do not silently transfer, and each new site gets its own calibration and a readiness report stating what its data can and cannot support.

## Part 14. Ethics, privacy and law

The ethics approvals held were written for a study. They probably do not cover publication, product development, third-party sharing, student annotators or staged events, so a consolidated amendment is being prepared covering staged events with adult volunteers, publication, product use, student annotators, storage and fairness strata. Recording at the Islamic institute
likely involves minors, so that approval is on the critical path. The annotator protocol needs signed confidentiality, access only through the annotation tool on the lab workstation with no downloads, a rule never to identify or discuss individuals, a route for reporting a real crime or a distressing scene, a two-person rule for sensitive clips, and face blurring wherever the task does not need faces.

Pseudonymous is not anonymous, and appearance and gait embeddings are biometric in substance. Pakistan has no enacted data protection law as of the sources used, so the platform is designed to the draft Personal Data Protection Bill and to GDPR as reference standards. This is engineering guidance and not legal advice. A consent-only volunteer face match to speed up labelling is the one face-related option kept open, and it would need an ethics amendment and its own isolated tool.

Fairness evaluation uses observable strata (attire type, lighting, crowd density) labelled by two annotators in a separate access-controlled file, never in the product database and never in training labels. Uneven abstention is reported as a finding. The system must never use the concealing-attire stratum to decide whether someone is searched, alerted on or excluded, and we propose the same for the section guess.

## Part 15. Where we are

### 15.1 Against the implementation plan

| Phase | Target | State on 16 November |
|---|---|---|
| 0 Foundations | before 13 Nov | Done: corrected docs, label schema, read-only footage index, reference clips, clock offsets, licence register |
| 1 End to end on CHIRLA | 14 Nov to 8 Dec | Mostly done: simulated annotator, annotation engine, judge protocol, live replay, live labelling, campus run. Four real bundles in production. Missing: Module 1 export bundles beyond falls, rehearsal datasets, proposer fine-tuning, a valid local-model agent measurement |
| 2 Campus readiness | 9 to 29 Dec | Mostly done and early: pre-screen, review queue sampler, review screen, scheduler, licence tags, image search, Module 2 repair, companion prior, concealing tag, strict models, simple review screen, timetable, sampling plan. Missing: PostgreSQL stack, new evaluation suites, coverage view |
| 3 Swap test and full evaluation | 30 Dec to 19 Jan | Not started as formal tasks: swap test script, readiness report per site, checking `parallax eval run --all` and `parallax demo run` against the acceptance criteria |
| 4 Campus run | after Phase 3 | Started early on one clip; the two-week index and the pose-on cache are waiting for the footage machine and the GPU |

### 15.2 Built and tested

The spine, bundle registry, the four pipelines, tracklet purity, adaptive crops, two-channel scoring with routing and abstention, joint assignment, open-set enrolment, site calibration, the cascade, the activity log, the agent loop, the evidence board, guardrails, replay, the API and the web app, strict mode, campus run, vision re-rank, the timetable, the importer, the sampling plan, the
annotation guidelines and menu, and CVAT. The suite has 488 Python tests and 13 web tests.

### 15.3 Built but not yet run for real

A full CVAT working session by annotators. Vision labelling on campus data (parked). The model judge on campus data (measured on public identity pairs only, so auto-accept is off). Vision re-rank of search against operator queries. The hardened Docker image. The section prior (designed only).

### 15.4 Not started or waiting

Module 1 bundles from Sana and the Module 3 export plus PostgreSQL move from Furqan. PostgreSQL with pgvector. New evaluation suites and the coverage view. The swap test, readiness report and one-command check. The aggression detector. The security core. Firebase alerts. Campus-stage training. The second site.

### 15.5 Open decisions

Split campus evaluation by day or by person. The ethics amendment content. Team and supervisor agreement on the research and product licence tag. Supervisor agreement on the concealing attire rule wording and on the companion prior. The annotators and their roles. Which cameras are the corridor and entrances. Where the two-week footage and its index live. The GPU model and VRAM from `nvidia-smi`.

## Part 16. What is left and how we will do it

This list is in a sensible order. Each item says how it will be done.

1. Build the two-week footage index where the footage lives, then run the sampling plan. Run `parallax data index` on the footage root in read-only mode with the clock offsets, then `parallax data sample` with the timetable and room map. Confirm the F08 to F10 mapping first.
2. Rebuild the campus cache with pose on, on the lab GPU, using RF-DETR and RTMPose. This unblocks real gait, falls and pose labels. Then rerun labelling.
3. Finish the clean re-embedding of the CHIRLA cache on Kaggle, download it, point the site at it, and recheck the identity numbers. Public data only.
4. Measure the agent properly on the lab GPU. Build the 150-case golden set, serve a local model, and score schema-valid tool calls and evidential soundness. If a model fails the thresholds, change model class. Report the local model as the headline and the scripted planner and any hosted model as reference rows.
5. Run the labelling programme. Decide annotators and roles, pilot the guidelines on about 20 windows, label the sampled windows with machine pre-fill, double-label at least 10 percent, adjudicate, and freeze a versioned and hashed release. Identities first.
6. Build the section prior once real identities exist. Add a section attribute with confidence, learn it from presence in timetabled classes, feed it to the re-identification router as a prior, keep the roll number slot off, and evaluate whether it helps without letting it decide anything alone.
7. Module 1: export the fall and aggression bundles (Sana), port the aggression branch into the runtime, and fit the per-camera model of normal on campus footage.
8. Module 3: export the matcher as a bundle with local vocabulary (Furqan), and measure the vision re-rank against operator queries.
9. Move the store to PostgreSQL with pgvector (Furqan) and make the suite pass on both databases.
10. Security core by 12 January: authorisation, investigator role with case reasons, audit, deny-list tests, TLS, secrets, safetensors and retention.
11. Alerts through Firebase, and the five analytics pages.
12. Phase 3: write the swap-test script and a readiness report for each site, check `parallax eval run --all` and `parallax demo run` against their acceptance criteria, and rehearse the January demo twice.
13. Deployment: build the hardened image, run Compose end to end, run the capacity benchmark, rehearse backup and restore, write the runbook, and schedule the 72 hour soak.
14. Train on campus labels on the lab workstation, gated on the release id, then evaluate on SEECS and the held-out Islamic institute site, report the gap by condition and run the season split.
15. Papers: P1 (annotation hours saved against agreement kept, with automation bias measured) about 10 March, P3 (evidence-grounded verdicts and replay) between 20 March and 10 April, P2 about 15 May, and drafts of P4 and P5 after the defence. Write methods and results from your own notes and data, and run similarity checks at weeks 20, 24 and 27.
16. Ethics: file the amendment, get the partner institute's position on publication, and train annotators before they see any footage.

Key dates. Code freeze about 11 January, mid defence 13 January, feature freeze 14 April, final defence 25 May. Capacity drops about 30 percent in December exams and during Ramadan, and annotation is paused in the five days before a demo.

The cut order if something must go: gait if it adds under 2 points over appearance, then open-set clustering with operator naming as a demo only, the Urdu caption subset, analytics pages from five to three, P2 to after the defence, the aggression branch, and the second site as a reduced transfer test. What is never cut: the search reason field and audit log, abstention as a verdict, a human sign-off on every event label,
and the rule that no number is reported without saying which component produced it.

## Part 17. Quick reference

### 17.1 Commands

```bash
pip install -e '.[serve,dev]'              # install; add [perception] on the GPU machine, [train] to train
parallax demo footage                       # synthetic 3-camera, 2-day footage with ground truth
parallax demo run                           # headless run of every tier, evaluation and replay
parallax serve --site <site.yaml> --port 8000
parallax campus run --video <path> --out <dir> --plan-only      # plan first, then run in resumable windows
parallax data index <footage_root> --out <work_dir>             # read-only footage index
parallax data timetable-import --xlsx <workbook> --out <csv>    # timetable for the cameras we have
parallax data sample --index <dir> --timetable <csv> --rooms <csv> --out <plan.csv>
parallax annotate cvat-push / cvat-pull                         # box and track correction in CVAT
parallax bundle import <zip> --promote                          # bring a trained model into the platform
parallax eval run --all                                         # every evaluation suite
python -m pytest -q                                             # CPU only, no network
```

### 17.2 Where to read next

`CLAUDE.md` for the rules and the stand-in list. `docs/IMPLEMENTATION_PLAN.md` for tasks and acceptance tests. `docs/PROGRESS.md` for the current state. `docs/CONTRACTS.md` for interfaces. `docs/LABELS.md` and `docs/ANNOTATION.md` for labels and the engine. `docs/ANNOTATION_GUIDELINES.md` for the instruction sheet. `docs/CVAT.md` for the CVAT round trip.
`docs/MODULE2.md` for re-identification. `docs/TRAINING.md` and `docs/OPERATING.md` for training and running. `docs/LICENCES.md` for the licence register. `docs/UI.md` for the design system. `running instructions.txt` for starting servers.

### 17.3 Glossary

Abstention: declining to answer when evidence is weak. Ambiguous: Module 2's verdict that evidence is too weak to decide. Bundle: a model packaged with its manifest, evaluation and calibration. Cascade: three tiers that spend effort only where needed. Cohen's kappa: agreement beyond chance. Embedding: a list of numbers that represents an image or text.
Evidence board: the agent's notebook of verified claims. Gait: how a person walks. Ground truth: a human-made answer key. Hash chain: records that each include the fingerprint of the previous one. Open set: the person may be someone never seen before. Pseudonymous id: a handle such as P17 with no name. Replay: reconstructing a verdict from the log. Section prior: the learned
chance that an id belongs to a section. Stand-in: a placeholder component that keeps the platform runnable until a real model exists. Tracklet: one person followed within one camera. Tier: a level of the cascade.
