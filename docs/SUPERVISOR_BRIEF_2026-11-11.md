# Parallax: one page brief for the supervisor meeting

Final Year Project, NUST SEECS, MachVis lab. Meeting date: 11 November 2026.

## What Parallax is
An automated agentic platform for campus surveillance. Shared perception runs once per frame (detection, tracking, pose, embeddings). Three modules sit on top: Module 1 detects anomalies (falls, fights, abandoned objects, unknown events), Module 2 re-identifies people across cameras and days with abstention, Module 3 searches people by text or by photo. A reasoning agent handles uncertain cases and operator questions, and every sentence it writes must cite verified evidence. Identities are pseudonyms such as P17. There is no face recognition and no inference of emotion or intent.

## Where the project stands
- Built and tested: the annotation engine, the review screen with playable clips, adjudication, study creation and the agreement dashboard, an automatic labelling run for every label type, search by photo, three user roles with server-side enforcement.
- Built, only partly proven: the person annotator (measured on CHIRLA, slow on CPU), Grounded SAM 2 (ran once on Kaggle, no accuracy number), CVAT (mock server only), the companion prior and the concealing garment analysis (synthetic data only).
- Waiting on people or data: the first human study, campus labels, multi-day footage of one person, full concealing garment ground truth.

## The annotation pipeline in one paragraph
Video is indexed read only, perception finds boxes, tracks and poses, Module 2 gives pseudonymous ids, and an Event Record (a fact sheet, not pixels) is written per clip or pair. A proposer (a rule or Qwen3-VL) guesses a label with a reason. A judge (rule checks plus InternVL3.5, a different model family) checks it. Routing sends anomalies to people always, and allows auto accept only for a task whose measured false accept rate is below a limit fixed in advance. A queue mixes uncertain, diverse, disagreeing and random items with 5 percent hidden gold. Annotators label, an adjudicator settles disagreements and "Not sure" items, and decided labels are released with a hash and per module exports. Everything is logged in a hash-chained event log. The design follows MAVEN (NVIDIA, 2026) with three changes: all models run locally, a separate judge is measured, and hidden gold measures the people too.

## Labels for every module
Shared: person box, track, pose (automated, audited). Module 1: anomaly class and severity, objects (person only). Module 2: identity, identity pair, tracklet purity, outfit id (person). Modules 2 and 3: clothing attributes and coverage level (person). Module 3: image-text description and search query (person). Anomaly classes in version 0.1: fall, fight, abandoned object, loitering, climbing, running, crowd surge, unknown.

## What we measured (public data, real runs)
- Person annotator on CHIRLA ground-truth boxes: recall 0.79 and 0.70 against 0.61 and 0.16 for the motion baseline, precision 0.995 and 0.84.
- Search by photo, clean Market-1501 model: rank-1 0.657 with faces masked and 0.707 unmasked (chance 0.107), 99 queries, 8 people.
- Model judge on 600 CHIRLA pairs: agreement 0.72 with ground truth, and it accepted 48 percent of wrong proposals, so auto accept stays off.
- Re-identification replay with the clean model: identity score about 0.5, wrong ids 43 to 45 percent.

## An honest correction
The CHIRLA-tuned appearance model had trained on 12 of the 13 identities used in our site tests. Our earlier site numbers and the 600-pair proposer numbers are therefore contaminated and are withdrawn. A clean model, trained on identities that do not overlap the test set, is now promoted for campus use without the full gate (Celeb-reID is not downloaded), so its site numbers still need re-measuring. The 0.92 label accuracy in our results file comes from a simulated annotator and is not a result. No human study has run yet.

## Weak spots and plan
Re-identification fails on clothes changes and across days. The heuristic gait channel adds nothing. Next: SkeletonGait on Kaggle, a silhouette channel test, the companion prior, a concealing garment analysis every 30 minutes, and real models instead of stand-ins everywhere. Done so far: the clean appearance model is promoted, the campus site file uses RF-DETR for detection and RTMPose for pose, and local Qwen3-VL-2B and Qwen3-4B servers (CPU, in Docker) are being set up. Still stand-ins or baselines: the gait channel, the aggression detector and the text-to-person matcher.

## Direction after this meeting
The Ambient-inspired plan of 10 November is a proposal for team discussion, and it needs the agreement of Sana and Furqan, who own several of its tasks. Our own run gives its starting point: on a classroom camera everyone is meant to sit, so loitering is meaningless there. The campus footage is mostly classrooms and corridors, so the next labels and analytics should describe routine events.

Tier A comes first. T5 extends the label schema to v0.2 with running to class, crowded corridors, door crossings, after-hours presence and static objects. T6 computes occupancy, flow, dwell and a baseline per camera per hour from normal footage, because real anomalies are rare. T2 draws boxes as an overlay at playback and never writes them into the video. T3 makes search accept any free text, shows how it was parsed and supports click to search. T10 separates a public marketing site from the lab-only platform. Tier B (zone and break-window rules, an audit review queue, console polish) follows. The agent trace stepper is the first thing to cut. Staged events wait for the ethics amendment. Operator role labels and behavioural role estimates are not built.

The plan already needs about 169 person-weeks against 54 to 63 available, so the order matters.

## Decisions we need from you
1. Agree to the companion prior (links identities that walk together on several days). It stays off until you agree.
2. Approve the wording of the concealing attire rule: an evaluation group that no decision code may read.
3. Confirm that the ethics approval covers face data in annotation and photo search, and whether faces may be left unmasked.
4. Agree the research and product licence tags, and the split rule for campus evaluation (by day or by person).
5. Approve a small human study with three annotators, and the wording for timing data.
6. Scope: confirm the Tier A order above, given about 169 person-weeks planned against 54 to 63 available.
7. Start the ethics amendment for staged events (consenting volunteers, first site only). It blocks that evaluation.
8. Timetable: is the class timetable available, in what format and for which sites? Without it we drop timetable based rules.
