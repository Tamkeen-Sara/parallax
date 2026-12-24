# Work log

One entry per finished task, newest at the bottom. Each entry gives the date and time, the task, and two
or three plain sentences on the problem and what was done about it, in conceptual terms rather than
code details. Entries are grouped under the version they belong to; `docs/VERSIONS.md` maps versions to dates.

# v0.4: Phase A (7 to 13 December 2026)

## 2026-12-07 00:25 - F1 Persistent identities

Every time the server started, it forgot everyone and began numbering people from P1 again, so the
same person could get a different id after a restart and an old id could be handed to someone new.
Now the system saves what it knows about each person (how they look, how they walk, when and where
they were seen, who they walk with, and the id counter) and reloads it on start, so people keep their
ids and new people always get a number that was never used. Wiping the data is now a deliberate step
that asks for confirmation.

## 2026-12-07 01:16 - F1 follow-up: memory after a restart and replayed footage

Two gaps were left. After a restart, the background step that tidies up identities had forgotten the
individual sightings from before, and playing the same recording again made the system think each
person was in two places at once, so it gave them new ids. Now the old sightings are reloaded (the last
24 hours), and the system recognises a replay because it is the same camera, at the same moment, with
the person in the same place, so it reuses the stored id and records nothing twice.

## 2026-12-07 01:49 - F2 Deterministic replay

Running the same footage twice could give different results: event and case ids were random, and
the agent's investigations ran on a separate thread racing the video, so what it saw depended on
timing. Now ids are derived from what was seen, every frame is processed in order, and
investigations happen at a fixed point in the footage, so two runs give exactly the same people and
events, which a fingerprint of each run proves. Replaying stored footage is now harmless everywhere,
not only in Re-ID: events, alerts, cases and activity summaries are recognised and not repeated. The
activity log was also fixed to count people who were still in view when its window closed. The live
wall now shows the server's frame and its time instead of a clip playing on its own in the browser.

## 2026-12-07 02:20 - F3 Site id everywhere and roles per site

The platform assumed one site, so two sites sharing a database would mix their people and events,
and an account was either allowed everything or nothing. Now every stored record says which site it
belongs to and each site only ever reads its own, old databases are converted on first open, and one
server can serve several sites with a site picker in the web app. Roles are held per site, with two
new ones (a read only viewer and a site administrator), so an operator of one site sees nothing of
another, and the screens hide the actions a role may not take.

## 2026-12-07 02:46 - F4 PostgreSQL with pgvector

The store only ever ran on a single SQLite file, and its schema changes were patched in by hand
when a database was opened. Now the same store also runs on PostgreSQL with pgvector, where
similarity search happens inside the database, and every schema change is a numbered migration that
is applied automatically, so old databases of either kind are brought up to date safely. The whole
test suite runs on both databases, which also caught a search bug where vectors of different sizes
in one collection crashed the SQLite search.

## 2026-12-07 04:40 - F5 Kaggle runner for any notebook

Only training configs could run on Kaggle, and every other notebook was pushed and fetched by hand
with nothing recording which code it ran. Now one command ships the code exactly as committed,
runs any notebook or script on Kaggle with the chosen datasets and GPU, brings the results back and
writes a record of the run (commit, datasets, duration, status, files); large outputs can stay on
Kaggle. Public derived datasets can be published privately, and campus data is refused.

## 2026-12-07 04:42 - F6 Licence register and site config skeletons

Phase A brings in new datasets and models, and the licence register did not list them, so nobody
could tell which ones a product build may use. The register now has every Phase A dataset (MEVA,
MEVID, the gait, face and attribute benchmarks) and every candidate model (face, attribute,
anomaly, fall, the model server), each tagged for research or product use, with unknown terms
marked to verify rather than guessed. Site A has a configuration skeleton that loads, ready for D1.

## 2026-12-07 05:05 - F5 fix: kernel names and following a run later

The first site A run was created on Kaggle under a different name from the one requested, because
Kaggle names a run after its title, so the laptop lost track of it. The runner now makes the title
match the requested name, and a new command picks up any run already on Kaggle (for example after
the laptop was switched off), waits for it and completes its record.

## 2026-12-07 13:15 - D1 complete: MEVA site A is on Kaggle

The site A download ran to the end on Kaggle while the laptop was off: 145 clips from 12 cameras
over two March days, with their activity annotations, GPS logs, camera models, MEVID annotations
and the site model, 629 files and 17.2 GB in all. Its manifest lists every file with its size and
checksum, the CC BY 4.0 licence and the selection seed, and it matches the committed selection
exactly, so later Kaggle runs such as the perception cache can attach this run as their input.

## 2026-12-07 16:40 - P1: the alert engine

Alerts used to come straight from Module 1, with no rules, no way to close an alert and no phone
delivery. Now every module and two new monitors (movement in zones, camera health) send signals to
one engine that applies each site's rules for five kinds of alert: anomaly, watchlist identity,
movement, analytics threshold and system health. Rules that mention attire are refused; every
alert moves through raised, acknowledged, resolved or false alarm with each step logged, a false
alarm becomes feedback for the module that raised it, and delivery goes to the web app and, once
the team creates a Firebase project, to phones. On a campus site, push is off by default and
carries no text derived from footage.

## 2026-12-07 17:05 - P1 follow-up: campus push decided

The team decided that phone notifications may be sent for campus alerts as long as they carry
nothing from the footage. Push is now on by default for campus sites when push is enabled, and the
notification there is always a fixed message with the alert id, which the phone opens on the lab
server; a site can still switch it off.

## 2026-12-07 23:45 - D2: smoke run passed, ready for the full site A run

The first test runs stalled because Kaggle allows two GPU sessions per account and two stuck
queued runs held both, so every new GPU run waited without an error; deleting the stuck kernel
freed them. The two clip smoke run then built a complete cache with tracks, poses, appearance,
SigLIP 2 and face records and the display proxies, but showed that pose and appearance ran on the
CPU, which would take a day for all of site A. The notebook now loads the GPU libraries for those
models and stops if they still miss the GPU, and site A is split into one run per day that are
joined on the laptop.

## 2026-12-08 00:18 - Kaggle runner: stuck queued kernels

The two site A cache runs sat in Kaggle's queue for hours even with both GPU slots free. The cause
was that each kernel had been pushed while its fresh code upload was still being processed, because
Kaggle briefly keeps reporting the previous upload as ready. The runner now pauses before trusting
that status and reports a kernel that stays queued for an hour as stuck with the recovery steps;
both day runs were pushed again from their saved folders and started at once.

## 2026-12-08 12:12 - Module 2: live labels no longer rerun the gait model every second

Replaying site A on the laptop covered only about three minutes of footage in half an hour, and a
profile showed almost all the time going into the gait model. The provisional id shown on a person
still in view is refreshed every second, and each refresh ran the gait model over that person's
whole, growing keypoint sequence. The live label now reuses its last gait result until the sequence
has grown by half, while the final decision when a person leaves still uses the full sequence.
Even so the gait model needs about four seconds per sequence on the laptop, so a Kaggle GPU run now
replays the site once, writes the calibration and records every gait vector in a memo that the
laptop reads back; calibration also covers the whole first day again instead of its first session.

## 2026-12-08 12:11 - P2: public analytics

Site analytics now come from what the pipeline already stores: occupancy per camera with peak hours,
flows between cameras, dwell time per zone, activity counts, the unknown person rate and camera
health, each served by its own route with the records it was computed from and the ground truth it
is checked against. On MEVA site A the Kitware activity labels give true activity counts and a lower
bound on how many people each clip holds, so the occupancy numbers are checked clip by clip; flows
and dwell wait for the GPS comparison in P3 and say so.

## 2026-12-08 12:42 - S1: the remaining stand-ins are checked, sites A and B move to PostgreSQL

Strict mode already refused stand-in detectors, appearance, gait and the scripted planner, but it
said nothing when the fall rule, colour based search or the SQLite development database ran in
place of the real components. It now names all three, and a real site that would use one refuses
to start unless its site file allows it on purpose. Sites A and B now use PostgreSQL with pgvector
in Docker, so site A runs without any database stand-in; the older development sites allow SQLite
explicitly.

## 2026-12-08 12:42 - Kaggle runner: every attached dataset is ready before a push

The site A replay sat queued for half an hour because it was pushed minutes after its new bundles
dataset was uploaded, the same trap as the code dataset earlier. The runner now waits until every
attached dataset of ours shows ready before it pushes, and skips public datasets of other owners
whose status cannot be read.

## 2026-12-08 15:46 - P2: campus analytics on synthetic records

The campus analytics are built now so that Phase B only has to connect campus data: attendance and
late arrivals or early exits against the timetable, phones out and heads down per two minutes of a
class, each person's activity mix, teacher activity, room state over the day against the schedule,
laptop and bag share, corridor flows, unusual events per camera and week, and recognition quality
sliced by attire. They read four record kinds that accept only the label values of the annotator
guide, and every analytic is tested on a synthetic class with known answers; none infers emotion or
attention, and attire is only an evaluation slice.

## 2026-12-08 21:00 - Kaggle runner: unfinished kernel sources are refused

The full site A replay sat in the Kaggle queue for hours because one of its inputs was an earlier run
that had ended in an error, which Kaggle cannot attach and drops at push time with only a warning.
The runner now checks that every earlier run it attaches finished successfully before it uploads or
pushes anything, and it treats that warning as a failure instead of letting the kernel wait.

## 2026-12-08 21:27 - Kaggle runner: no more hours in the queue

Our GPU runs kept waiting in Kaggle's queue for hours. Three causes were found: the kernels never
named a GPU type, so they waited in the queue of Kaggle's default GPU (the same kernel on a T4
started in 30 seconds); an earlier run with an error was attached as an input; and nothing checked
the weekly GPU quota. Every GPU push now asks for a T4, the runner refuses a failed input or a
nearly spent quota before it uploads anything, and a run still queued after ten minutes is pushed
again on the other GPU type, up to three times, without ever deleting a kernel that has older versions.

## 2026-12-08 21:33 - ONNX models use the GPU on Kaggle's new image

The full site A replay ran on Kaggle but its gait model had silently fallen back to the CPU. Kaggle's
new image advertises TensorRT without the libraries it needs, and our models asked for every
advertised provider, so onnxruntime gave up on the GPU altogether. All ONNX models now ask for CUDA
and then the CPU through one shared helper, never TensorRT, and a test reproduces the Kaggle case.

## 2026-12-08 21:41 - P3: ground paths and the trajectory API

To show where a person actually walked, and not only which cameras saw them, each sighting on a
camera with a public camera model is now projected onto the ground: the bottom of the person's box
becomes a point in metres on the site, and with the model origin a latitude and longitude. One
identity's path is served as its sightings in time order, each with its clip and ground path, plus
the moves between cameras with their transit times. Six of site A's twelve cameras have models.

## 2026-12-08 22:20 - P3: camera transition times and the check against GPS

Module 2 now learns how long people take to walk between each pair of cameras and refuses a match
that would need a crossing much faster than anyone was seen to make. The ground paths were checked
against the public GPS tracks of the MEVA actors: as published, the camera models' frame is turned
half a circle from true north, and once corrected the paths meet the GPS tracks; matching each path
to its nearest logger is only about twice as likely as chance, so both numbers are reported together.

## 2026-12-09 09:40 (PKT): One time zone per site

Recording start times carry no time zone, so the same recording became Unix times five hours apart on a Kaggle machine and a Pakistan laptop, which broke cache matching and would have broken GPS comparison. Each site now declares its time zone, naive times are read in it when the site file loads, and every wall clock reading (days, hours, clip labels, after hours rules) uses the site clock; old caches still match through the offset they stored. The site A database needs a fresh replay because it was written under the old rule.

## 2026-12-09 09:49 (PKT): U2 step 1, the five area shell

The console had two navigations and features hidden inside other pages, so it now follows the approved information architecture: a rail with Monitor, Investigate, Insights, Label and Admin, each opening on a landing page with one line on its purpose, its screens and a small live summary from the server. Every old address redirects to its new place with its parameters, Photo search, Ask and Alerts became their own screens, the admin tab bar is gone, and the theme choice moved to the profile with Sage as the default.

## 2026-12-09 22:48 (PKT): U2 step 2, 3D libraries loaded only where used

The 3D views need three.js and the React Three libraries, which are large, and the audit asked that working screens never wait on 3D. They are now a separate download that a 3D page starts only after it has painted once, and never on a browser without WebGL, where the page keeps its flat layout; a test checks both cases.

## 2026-12-09 22:52 (PKT): U2 step 3, the 3D landing hero

The home page opened on a flat mock of the console and still said the platform uses no face recognition, which is no longer true. It now opens on a 3D miniature of a site rebuilt from the approved reference: the camera flies in and orbits, cameras sweep their view cones, people walk with ids, an alert pulses, and floating screens show the active site's live camera streams for a signed in account, with live counts of cameras, open alerts and identities from the server. The model and walkers are labelled as an illustration, "Open the live view" flies down and opens the live wall (through sign in for a visitor), and the words stay readable before the scene loads and without WebGL.

## 2026-12-09 23:06 (PKT): U2 step 4, Monitor, Site in 3D

Operators had no view of the site as a whole, so Monitor gained a 3D view that draws any site from one layout: site A from its KRTD camera models, the campus from a SEECS floor plan file until the phone scans arrive. People stand where their camera's model puts their feet (the live feed now carries that ground position), cameras without a model show how many people they see, cameras with an open alert pulse, and clicking a camera flies to it and opens its live stream; without WebGL the page shows the same site from above. The 3D scene colours moved into the theme file with every other colour.

## 2026-12-09 23:57 (PKT): Campus site view with the right camera ids

The SEECS floor plan names its cameras by folder code (F01 and so on), while the local campus sites name the same camera cr01, so the 3D view could not connect the plan to the site's live feed. A site can now map its own ids onto the plan's ids, and the plan marks which of its cameras the site actually streams: those open a feed, the rest are drawn faded with a note. A mapping to a camera the plan does not have is refused instead of silently ignored.

## 2026-12-10 00:19 (PKT): A local reasoning model that runs on the laptop

The 8B Qwen3 model needed more memory than the laptop's Docker allowance, so the agent could not run here. Site A now uses qwen3:1.7b in the local Ollama container, which answered a realistic two-tool reasoning step correctly in 71 seconds on the CPU (about 6 tokens a second); the agent's per-answer and per-case time limits were raised to match, and the lab workstation keeps the 8B model.

## 2026-12-10 00:27 (PKT): Site A buildings in the 3D view

The site A view showed cameras over an empty ground because MEVA's building model is 83 MB, too large for git or a browser. A Kaggle kernel now downloads the public model, confirms that every KRTD camera stands a few metres above the model's surface (so both share one frame), cuts it to the area around the cameras, turns it by the same 180 degrees as the ground paths and reduces it to a 1 MB file kept in the data folder. The server offers that file to the 3D view, which draws the buildings, stands each person on the ground under them, and says plainly when the file is missing or fails to load.

## 2026-12-10 00:27 (PKT): C1, CLIP-ReID with both training stages

Our appearance model only had CLIP-ReID's second stage, which reached Rank-1 93.9 on Market-1501, below the paper. The first stage is now in the training code: with both CLIP towers frozen it learns a short text description for every training identity, and the second stage then also pulls each image towards its identity's description. Tests check the prompt layout, that the stage learns descriptions that tell identities apart, and a full two-stage run on a tiny model; the real run is configured for a free Kaggle GPU and its number will go in the components table once it finishes.

## 2026-12-10 00:30 (PKT): C10, the local reasoning model served on Kaggle

The site A replay on Kaggle always used the scripted planner because the kernel had no model server, so the real agent had never decided a site A case. The replay script can now start Qwen3 with vLLM on the kernel's two GPUs, in a separate environment so it cannot disturb the perception libraries, send every uncertain case to it, and score evidential soundness and exact replay on those cases at the end. The run is pushed; its numbers go in the components table when it finishes.

## 2026-12-10 00:32 (PKT): C6, text person search with IRRA's losses

The text search model reached person Rank-1 57.6 on RSTPReid, below the 60.2 that IRRA reports for the same CLIP backbone, because it was trained with plain contrastive learning. A third version of the notebook adds two of IRRA's training signals: matching the whole distribution of caption and image similarities in a batch to the true matches, and an identity classifier on both the image and the caption features; a dry run on a tiny model checked that both losses train. IRRA's masked word reasoning and its 384 by 128 input are left out and will be named as the remaining differences when the result is recorded.

## 2026-12-10 00:34 (PKT): Kaggle queue retries refused pushes

The helper that waits for a free Kaggle GPU slot gave up after the first try, because the Kaggle command line reports success even when it refuses a push for having no free GPU session, and a quoted program path could not be started on Windows. It now decides from the refusal message instead of the exit code and removes the quotes, and a test checks that a refused push is retried until it is accepted.

## 2026-12-10 00:46 (PKT): C10 run fixes for Kaggle

The first Qwen3 agent run on Kaggle failed in under two minutes: Kaggle's Python cannot create a plain virtual environment and vLLM has no build for that Python, and the runner had moved the job to a single older GPU that vLLM cannot use. The model server now gets a Python 3.12 environment made with uv, and an agent run waits for the two T4 GPUs instead of failing over to another card.

## 2026-12-10 00:56 (PKT): U2 step 5, Monitor, one camera

There was no page for a single camera: an operator could see it only as one tile among many, with no history of what it had raised. The new camera page shows its live feed, its health from the running pipeline (frame rate, frames processed, newest footage time, processing time per frame) and every event it raised on a timeline and in a list that open the evidence. Live tiles and the 3D view link to it, and it links back to the 3D view with that camera in focus.

## 2026-12-10 01:00 (PKT): U2 step 5, Investigate, the events list

The audit found no way to browse past events: they could only be reached one at a time from an alert or a camera. Investigate now has an events list, newest first, filtered by kind, status, camera and footage time, with each row opening the event's evidence or its camera page and an empty state that says whether nothing exists yet or the filters are too narrow. The time input helper that two search pages had each copied now lives in one shared place.

## 2026-12-10 01:46 (PKT): Footage times in each site's own time zone

The web app showed every time in the viewer's zone, so site A, recorded at UTC minus four hours, appeared about nine hours off from what its cameras recorded when opened in Pakistan. The server now tells the app each site's zone, and the app shows footage times in it, reads typed times on the site's clock, groups by the site's calendar day and shows the zone as a UTC offset beside the footage clock; tests check the conversions for site A and Pakistan. The Kaggle job queue also now retries a job stopped by a dropped connection instead of giving up.

## 2026-12-10 01:52 (PKT): Trajectory replay of one identity on the site

An operator could see the cameras where a person was seen, but not the path they walked across the site. A new replay screen, opened from the identity page, plays the path in the 3D site view (or a flat plan when the browser has no WebGL): a marker walks along the ground where the camera model can place it, the camera lights up where it cannot, and the gaps between cameras are shown as moves with their transit times. The operator can play at several speeds, scrub, jump to any sighting and open its clip.

## 2026-12-10 02:00 (PKT): Watchlist of identities to be alerted about

Until now the only watchlist was a fixed list of ids typed into an alert rule, with no reason, no end date and no record of who added whom. The watchlist is now its own list: an operator adds an identity from its page, from a photo search result or by its id, gives a reason (never attire) and a period of at most 90 days, and every addition, change and removal is logged with who made it; viewers cannot see it. A new default rule alerts on confident sightings of anyone listed whose entry has not run out, and the screen warns when no rule uses the list.

## 2026-12-10 02:11 (PKT): Licence register entry for the small local agent model

When site A switched its agent to the smaller Qwen3 1.7B model so it runs on a laptop, the licence register was not updated, and the check that every model named in a config has a licence tag failed. The register now lists it under the Qwen3 family, which is Apache 2.0 and tagged for the product build.

## 2026-12-10 02:16 (PKT): C1 result, CLIP-ReID with both training stages on Market-1501

The appearance model had been trained with only the second stage of CLIP-ReID and sat 1.5 points of Rank-1 and 2.7 of mAP below the paper. With the prompt learning stage added, the Kaggle run reached Rank-1 95.2 and mAP 89.2 against the paper's 95.4 and 90.5; the time box (one run plus one fix) is used, so the remaining gap is recorded in a new components results table and the task is closed. The bundle is staged in site A's registry but not promoted yet.

## 2026-12-10 02:16 (PKT): C10 agent run, reasoning parser for vLLM 0.8.5

The Kaggle agent run stopped at start because the pinned vLLM version does not know the Qwen3 reasoning parser by name. It now uses the DeepSeek R1 parser, which reads the same thinking tags, with reasoning turned on, and the run is queued again.

## 2026-12-10 02:22 (PKT): C10 agent run, transformers pinned for vLLM 0.8.5

The second attempt got past the parser but vLLM stopped while loading the Qwen3 tokenizer, because the install pulled the newest transformers, which no longer has an attribute that this vLLM version reads. The run now installs the transformers release from vLLM 0.8.5's own time beside it and is queued again.

## 2026-12-10 02:33 (PKT): Insights analytics screen

The site analytics (occupancy, flows between cameras, dwell, activity counts, unknown person rate and camera health) were computed by the server but had no screen. Insights now has one: a choice of footage day on the site's own clock, camera and bin size, four headline figures, a small chart per camera of people in view over time with the peak hours of the day, and a table for each other analytic, each block naming the records that produced it and the ground truth it is checked against. The charts use a single colour because every mark counts one thing, and each has its numbers in a table as well.

## 2026-12-10 13:58 (PKT): Insights classes screen on a synthetic week of classes

The class analytics (attendance against the timetable, late arrivals, early exits, phones and heads down, teacher activity, room state, corridor flows) had no screen and no data to show before campus data is connected. A new command writes an invented week of classes for pseudonymous synthetic students into a site marked synthetic, and the new classes screen lists every class with its figures, opens one to show what was visible over the class, and says on every view that these records are invented and are not results. Room state also no longer counts an unobserved night as an empty room.

## 2026-12-10 14:19 (PKT): Serving without the live pipeline needs no footage

The server refused to start for a site whose footage was not on this machine even when asked not to run the live pipeline, which blocked showing a stored site or the synthetic classes site. The footage check now runs only when the live pipeline will read footage.

## 2026-12-10 14:32 (PKT): C10 agent run, thinking model and tool choice

The third Kaggle run started vLLM correctly, but every request was rejected because the client demanded a tool call, which vLLM enforces as strict JSON, and Qwen3 opens every answer with its thinking; each case then fell back to the scripted planner, so that run's numbers are not agent results and are not recorded. The client now lets the model choose its tool calls, gives it room to think, reads tool calls written in the reply text when the server does not parse them, and keeps the thinking out of the logged reply.

## 2026-12-10 14:36 (PKT): Sign in page no longer says there is no face recognition

The sign in page still promised no face recognition and no names, which stopped being true when the team allowed face recognition as a pseudonymous identity channel on 6 December. The line now only says that an administrator approves accounts.

## 2026-12-10 14:43 (PKT): Label releases and pipeline quality screens

Label releases and the annotation pipeline's measured quality could only be read from files and the command line. The Label area now has a releases screen, listing each frozen release with what it holds, whether its sources may be shared and the models trained on it, with its datasheet one click away, and a pipeline quality screen with proposer and judge accuracy per label type, which judges may auto accept and why, the refinement loop's findings, and the state of the retraining loop. Review numbers that came from the simulated annotator are shown in their own marked table so they are never read as annotation results.

## 2026-12-10 14:50 (PKT): Alert rules screen

Alert rules existed on the server but could only be changed through the API, so a site administrator had no way to see what raises an alert or who receives it. The Admin area now has an alert rules screen that states each rule in a plain sentence, turns rules on and off, and edits them with condition fields that follow the rule's kind, together with recipients, channels and severity. When the server refuses a rule, for example one that mentions attire, the screen shows its reason, which is now a single readable sentence instead of the validator's raw output.

## 2026-12-10 15:55 (PKT): C1 kept as a reproduction result, C6 runs recorded

The two stage CLIP-ReID reproduction matched the paper on Market-1501, but it was trained on that benchmark alone, so the team kept the CHIRLA tuned appearance model in production on site A and recorded C1 only as the reproduction result. Both text to person search runs are now in the component table beside IRRA's 60.2 rank-1 on RSTPReid: version 2 reached 57.6 and stays in production, and version 3, which added IRRA's extra losses, reached 54.8 and was not imported.

## 2026-12-10 16:04 (PKT): First real run of the local reasoning agent (C10)

After the tool call fix, Qwen3-8B on a Kaggle GPU decided all ten uncertain cases on MEVA site A, with no failed request and no fallback to the scripted planner. It abstained on half of them, two of its eleven explanation sentences cited claims that were not verified and were removed by the guardrail, and all ten cases replayed exactly from the log. The files first read for this run were left over from the previous failed run, so this run's outputs were downloaded again into their own folder before anything was recorded.

## 2026-12-10 17:06 (PKT): Local models no longer charged against the cost budget

The agent's cost budget priced every token at hosted API rates by default, so a local model that costs nothing per token could still be stopped, which happened to one case in the first real run on site A. Token prices now default to zero and only a site that uses a hosted API sets them, so local runs are bounded by their round and time limits.

## 2026-12-10 17:27 (PKT): Keypoint gap measurement for the gait model (C5)

The gait model is OpenGait's published SkeletonGait checkpoint, trained on GREW keypoints from HRNet, while Parallax feeds it RTMPose keypoints, and GREW itself needs a licence agreement. The team chose to measure the gap on public CHIRLA instead: a new pose backend runs any exported heatmap model, and a Kaggle job exports HRNet, builds the CHIRLA cache once with each pose model on the same boxes, and compares joint positions, the keypoint shift report and gait-only cross-camera retrieval. The result will be our own measurement and is not compared with the paper's GREW number.

## 2026-12-10 17:56 (PKT): Results screen

The project's recorded results lived in JSON files that only the training page partly showed, and the component table, which compares each reproduction with the paper, was not shown at all because it was stored in a different shape. The API now gives every results file the same shape, and the Admin area has a results screen that lists every table, puts the component reproductions first with their gap to the paper marked, shows numbers exactly as recorded, and keeps each report's limiting notes beside its numbers.

## 2026-12-10 19:05 (PKT): Each site keeps its own clock, path answers open the replay, footage plays beside a records-only site

When one server held two sites with different time zones, the site loaded last set the clock for both, so the agent told site A's times in Pakistan time. Each request and background thread now reads the zone of its own site. An answer about where someone went now opens the replay of that path across cameras instead of a clip from one camera, and a records-only site such as the invented week of classes no longer stops the other site's footage from playing.

## 2026-12-10 20:06 (PKT): C5 keypoint gap measured on CHIRLA

The gait model was trained on keypoints from HRNet, while Parallax feeds it keypoints from RTMPose, so we ran the published SkeletonGait checkpoint on the same CHIRLA people with both estimators. RTMPose joints sit about 2 percent of body height away from HRNet's, which costs gait about 9 points of same-day Rank-1, but gait is near chance across days with either estimator and the fusion gives it no weight, so on CHIRLA the identity decision rests on appearance alone. The demo site called campus is also now described as what it is, public CHIRLA and Avenue footage.

## 2026-12-10 21:14 (PKT): Sharper person pictures, and the crowding limit as a setting

Every person picture kept for review was squashed to 64 by 128 pixels, which threw away the detail a reviewer needs to tell two people apart and stretched short crops out of shape. Pictures now keep their own shape and are only shrunk when taller than 256 pixels, never enlarged. How much another person may overlap a box before that frame stops counting toward someone's enrolment picture is now a setting rather than a fixed number, so it can be tested against identity truth.

## 2026-12-10 21:53 (PKT): Full-size person pictures for site A, cut on Kaggle

The laptop replays site A from half-size copies of the recordings, so the pictures of each person were small and blurred, and enlarging them cannot bring back detail. A new job chooses up to eight uncrowded frames of every tracklet from the stored boxes, cuts those boxes from the full-size originals on Kaggle, and puts the sharper pictures in place under the same names, keeping a copy of every picture it replaces. Local runs of the agent on site A now use the small Qwen3 model in its Ollama container instead of the scripted planner whenever that container is running.

## 2026-12-10 23:01 (PKT): Sites, data and jobs, audit log and notification screens

Four screens of the new layout were still missing. Site administrators can now see each site they run with its cameras, models and the identity calibration actually loaded; the data behind a site and every Kaggle run with its status; and a read-only audit log of what people did, taken from the tamper-evident event log. Every person can also choose which kinds and severities of alert reach them on each site and remove a registered phone, and alert delivery honours that choice; on a campus site none of these screens shows a recording or file name.

## 2026-12-10 23:01 (PKT): Tested a minimum of frames before a person is called known

Person 3 on site A had been matched to strangers from glimpses of one or two seconds, so Module 2 gained an option that leaves such a short match ambiguous until the person has been seen for enough frames. On CHIRLA, with an appearance model that never saw that footage, a 15 frame minimum did not lower the wrong identity rate (0.533 against 0.547), so the option stays off everywhere. The run also showed that more than half of the identity decisions are wrong on footage the appearance model has not seen, which is the real cause to work on.

## 2026-12-10 23:58 (PKT): Telling merged identities from split ones, and a Kaggle sweep of Module 2 settings

The wrong identity rate counted two different failures together: one person given several ids, and two people given one id, which is what showed strangers as person 3. The identity metrics now report both shares apart, and site calibration can be told how much worse a wrong id is than a missing one. A Kaggle job replays Module 2 on the CHIRLA cache with several settings at once, running the gait model once on the GPU and reusing its output, so a comparison that took three hours per setting on the laptop runs in one job.

## 2026-12-11 00:04 (PKT): Demo script for site A, a test button per alert kind, and an index of the results

The demo script still described the old campus site and screens from before the redesign. It now walks through the five areas on MEVA site A, restarts the server halfway to show that identities survive, and raises one alert of each kind from a new "Test the rules" panel on the Alert rules screen, which sends a scripted signal made to meet the first rule of each kind that is on. A new results/README.md lists every results table with the run that produced it.

## 2026-12-11 00:18 (PKT): A page audit that opens every screen as every role

A new script signs in as each role, opens every page of the web app with real ids filled in, and records placeholder text, stand-in banners, console errors, failed API calls and empty tables, with a screenshot of each page. Its first run on site A found four problems: an annotator was refused their own notification settings, the training page printed a bare "None" where a sentence belonged, and the 3D replay page timed out on a full-page screenshot. All four are fixed.

## 2026-12-11 00:44 (PKT): A field map of every screen, and plain words where the interface showed raw values

Every page of the web app is now mapped to the route that serves each field and the code that produces it, with each producer marked real or stand-in. The event page described an alert as raw JSON and now lists what the detector measured in labelled sentences; the evaluation page gives each pass mark the reason it sits where it does, separates gated metrics from the rest, and opens each run with what passed, what failed and what moved since the pinned version. Cameras whose recording has not started yet no longer fill the browser console with errors, and the last bare "None" and "n/a" values became sentences.

## 2026-12-11 00:45 (PKT): Site B moves off ground truth boxes and onto the local agent

Site B still drew its people from the dataset's own ground truth boxes and keypoints and asked a hosted model for its reasoning, both of which Phase A counts as stand-ins. The site now names RF-DETR, RTMPose and the local Qwen3 model like site A, and a Kaggle job builds its perception cache on a GPU so the laptop replays it without running the detector. The ground truth stays on disk as what the identity suite scores against.

## 2026-12-11 00:51 (PKT): A link that names a site now opens that site

The server tells people to add ?site= to the address to choose a site, but the web app ignored it and kept whichever site the browser had chosen last, so the page audit of site B had mostly been looking at site A. The web app now takes the site from the address when one is named, for its API calls and for the cookie that images and clips follow.

## 2026-12-11 01:15 (PKT): Pages paint before three.js arrives, and the 3D scenes guard their frame rate

The 3D libraries were meant to load only on 3D pages after the first paint, but the build had put React and a small loader helper inside the 3D bundle, so every page downloaded about a megabyte of three.js before it could show anything. React and the helper now have their own bundle and a measurement script confirms the 3D bundle arrives after the first paint. The default Sage theme no longer runs a bloom pass it barely showed, and a scene whose frame rate keeps falling lowers its resolution and drops bloom.

## 2026-12-11 01:35 (PKT): One evaluation command per site that writes its own results table

Phase A asks for a single command per real site that runs every evaluation suite and records the numbers where the Results page and the report can find them. Sites A and B are now listed by id, so the command accepts the site's name, and a run on either writes a results table and keeps one line per site in the results index with the run id and the code commit. The orchestrator suite now leaves out cases closed by the scripted planner, since those are not the reasoning agent and must never be reported as results.

## 2026-12-11 01:40 (PKT): A face channel for Module 2, off until it is measured

Module 2 matched people on clothing and gait only, although the perception cache already held a face vector whenever a clear face was visible. Each tracklet now keeps the mean of its clear, unoverlapped faces, each identity learns a face profile that survives a restart, and a match can weigh the face beside appearance and gait, without fading over time because a face does not change with clothes. The weight stays at zero until a replay on site B shows the channel helps, which is the next measurement.

## 2026-12-11 01:40 (PKT): Site B replays from its own RF-DETR cache

A Kaggle GPU ran RF-DETR, RTMPose, the clean appearance model, SigLIP 2 and the face channel over the six site B recordings in twelve minutes, and the site now replays that cache. Site B reports no stand-ins, and the cache carries ground truth identities on almost every person, which the identity suite and the face measurement need.

## 2026-12-11 01:43 (PKT): Wrong identities cut by a third with a stricter calibration

A Kaggle sweep replayed Module 2 on the CHIRLA site with one setting changed at a time, to find what drives the wrong identities behind the person 3 problem. Making a wrong id cost four times a missing one when the site calibrates its thresholds halved the share of people shown under someone else's id (0.30 to 0.17), lowered the wrong identity rate from 0.53 to 0.37 and raised IDF1 from 0.42 to 0.52, while about five points more of live sightings wait for an id. That cost is now the default; stricter overlap rules, provisional merging and switching off consolidation did not help as much or made things worse.

## 2026-12-11 01:47 (PKT): Site results never include synthetic footage

The first run of the per-site evaluation command spent ninety minutes rendering synthetic video for the companion prior suite, whose numbers could never be reported as results anyway. A run that becomes a site's results now leaves out every suite tagged synthetic or demo before it starts, and the results file names what was left out and why.

## 2026-12-11 02:10 (PKT): Face channel measured on site B and turned on there

The face channel had been wired into Module 2 with weight 0, so it could not change any decision until it was measured. A sweep on site B's real perception cache showed that a face weight of 2 cuts identities that mix two people from 26 percent to about 2 percent and raises IDF1 from 0.57 to 0.60, at the cost of a few more split identities. Site B now uses weight 2, site A stays at 0 until it has identity truth, and the results file records that no setting yet keeps a person's id from one day to the next.

## 2026-12-11 02:16 (PKT): Site B pages stop describing site A

The audit of site B found pages that still spoke as if every site had a floor plan and identity truth: catalogue texts began with the word None, the analytics pages said ground truth was missing on a site that has it, and the replay map drew an empty square. These texts now follow the site that is open, the replay page explains in one sentence why no map can be drawn, and site calibration can use its own throwaway database even when the site forbids development stand-ins.

## 2026-12-11 02:20 (PKT): C4 face models checked against their published number

Before trusting the face channel, the face detector and face embedding it uses had to be shown to work as their authors report. Run on the standard LFW face verification benchmark on a Kaggle machine, with our own detector finding every face instead of the benchmark's ready-made boxes, the pair reached 99.47 percent accuracy against a published 99.40, so C4 is done and recorded in the components table.

## 2026-12-11 02:55 (PKT): CHIRLA licence row checked against its dataset card

The licence register named the wrong authors for CHIRLA and had never been checked against the source. The row now cites the paper correctly, is dated as read, and is tagged for research only, because the dataset card rules out deployments that watch real people without consent. A note explains why training, the official benchmark and the replayed demo site are inside that limit and what a product must never do with this dataset.

## 2026-12-11 02:56 (PKT): Site B passes the page audit with no findings

On site B the live wall asked each finished camera for a stored recording and got an error back, because that site has none yet, so every visit logged three failures. A known camera without a recording now gets an empty answer, the same rule the camera snapshots already follow, while an unknown camera is still an error. With this and the earlier wording fixes, the audit of every page under all four roles found nothing on site B.

## 2026-12-11 02:58 (PKT): C2 recorded for Celeb-reID from the existing clothing change model

The clothing change appearance model trained in October had been scored on the official Celeb-reID test split but never entered in the components table. It reaches 65.6 percent Rank-1 against the 51.2 the plan asks for, so that half of C2 is recorded, with a note that the same kind of training hurt identity on CHIRLA and that the MEVID half is still to run.

## 2026-12-11 03:28 (PKT): Licences of the C7 and C9 components recorded

C7 and C9 needed models whose terms had never been read. The anomaly method's authors release their code under a research only university licence, so it is tagged research and only ever run inside a Kaggle kernel, while our own reimplementation is recorded with each of its parts; the optical flow weights are research only because they were trained partly on a non-commercial dataset. The attribute baseline's repository has no licence at all, so C9 is built from the paper alone, and PA-100K is recorded as CC BY 4.0.

## 2026-12-11 03:32 (PKT): C8 fall model set against a published Le2i protocol

The fall model had only been measured on rooms we chose to hold out, with no published number beside it. OmniFall publishes a Le2i split that tests on exactly those Home rooms, so the existing scores were restated in its terms: the production model finds 65 percent of falls with no false alarms (F1 0.79), against 0.96 for OmniFall's video model, which trains on far more data. The gap and the difference in training data are recorded with the row.

## 2026-12-11 04:14 (PKT): P2 occupancy check fixed and P3 measured on site A

The occupancy check counted MEVA actor ids as people, but those ids are track fragments and can include doors and vehicles, so 85 percent of clips looked as if people were missed. The bound is now the most labelled people at a single moment, and clips the pipeline has not processed are left out instead of counted as failures: 1 of 101 checked clips falls below it. The trajectory check against GPS was run as well; its matches barely beat a shifted clock control, so the 5.7 metre path error is recorded with that warning, and transition times wait for the second day of site A to be processed.

## 2026-12-11 04:30 (PKT): U3 checked on every page by the page audit

Self explaining pages were a checklist item with no way to tell whether every page met it. The page audit now fails any page that has no heading or no sentence under it saying what the page is for, and it waits for the sign in check to finish so a slow server cannot make a page look empty. The live wall and the case page gained their purpose sentences, and both sites pass with no findings.

## 2026-12-11 04:49 (PKT): C7 reproduced with the authors' own anomaly pipeline

The chosen anomaly method reports 93.7 percent frame AUC on Avenue, and its authors publish code under a research only licence together with their precomputed features. Run inside a Kaggle kernel as a separate program, with frame labels built from the official Avenue masks, it reached 93.3 micro and 96.3 macro AUC, matching the paper within half a point. Our open licence reimplementation of the same method is still running and will be recorded beside it as the product path.

## 2026-12-11 06:20 (PKT): P3 result shown as tables

The trajectory result for site A held its numbers only as nested fields, so the results page had nothing to draw and a results check failed. The evaluation now also writes a table of path error per camera that ends with the shifted clock control, so the reader sees how many matches happen by chance, and a table of transition error per camera pair once held out moves exist.

## 2026-12-11 06:24 (PKT): C9 pedestrian attributes on PA-100K

Module 3 needs attire attributes for search, so we reimplemented the ResNet-50 strong baseline for pedestrian attributes and trained it on PA-100K on a Kaggle GPU. It reached 79.1 mA against the paper's 80.4, with example based F1 within a third of a point. Hat, the head covering attribute, is the weakest attire attribute at 68.3 mA, so a head covering filter will need its own threshold and its own reported number.

## 2026-12-11 06:48 (PKT): C3 appearance model scored on the CHIRLA benchmark

The checklist asked how our appearance model compares on CHIRLA's own long term re-identification protocol. We downloaded the benchmark crops, scored the four scenarios the way the leaderboard does, and ran two models: one trained on Market-1501 only, which is the fair comparison, and the production model, which was fine tuned on CHIRLA people and is labelled as not comparable. The clean model beats both ResNet leaderboard baselines in every scenario but trails SapiensID on the two long term scenarios, which is where clothing changes make appearance alone weak.

## 2026-12-11 07:05 (PKT): One event log chain with several writers

Replay on site A failed for every case although each replayed verdict matched, because the hash-chained log had forked: a bundle import wrote a record while the server was running, and the server then chained its next record onto the head it remembered from start up. Each append now takes a lock shared across processes and chains onto the last record actually in the file, and a test with two writers on one file holds the case. The fork already in the site A log is left untouched, since the log is append only.

## 2026-12-11 07:08 (PKT): Evaluation suites on site A

The single evaluation command ran every suite that has data on this machine against site A: Market-1501, CHIRLA long term, RSTPReid search and the live monitors pass, three suites are listed as not scored with the reason, and the orchestrator suite fails. That failure is the forked event log, not the agent, since every case replayed to the same verdict, and the result file says so.

## 2026-12-11 17:08 (PKT): Site A event log archived and a new chain started

The site A log stayed broken at record 2444 even after appends were fixed, and an append only log must never be rewritten, so every replay on site A would keep failing. A new command closes a log unchanged under a dated name and starts a new chain whose first record holds the old file's name, its checksum, its last hash and where it broke. Site A now runs on the new chain, and the archived file is kept as it was.

## 2026-12-11 18:05 (PKT): Attribute filters in person search

Module 3 could search by text and by photo but not by what a person wears or carries, which the Phase A search item asks for. The C9 model now has a bundle type of its own: it scores every closed tracklet for attire and carried objects, and a search that says "hat" or "long coat", or names an attribute directly, keeps only the people above that attribute's threshold, chosen on held out data. Sex and age are deliberately not offered for search, attire never raises an alert, and without the bundle an attribute search returns nobody and says why.

## 2026-12-11 18:43 (PKT): Open licence C7 anomaly model on Avenue

The authors' code for the attribute based anomaly detector reached the paper on Avenue but carries a research only licence, so the product needs its own version built from open parts. The reimplementation with Mask R-CNN, RAFT flow, keypoint R-CNN and CLIP scores 0.786 micro AUC against the 0.857 the paper itself reports with RAFT, so it is recorded as not reached. Motion alone comes close to the target while the pose and appearance channels pull the total down, which points to the pose model as the next thing to fix.

## 2026-12-11 18:45 (PKT): Evaluation suites on site B

Site A had a full evaluation record but site B, the CHIRLA site, did not. The single evaluation command now has a record for site B as well: Market-1501, the CHIRLA long term table, RSTPReid text search and the live monitors pass, while Avenue, the fall set and Celeb-reID are listed as not scored because their data is not on this machine. The agent suite is also not scored, because every case on site B was closed by the scripted planner, and that is not the reasoning agent.

## 2026-12-11 19:02 (PKT): Second run of the local agent on site A

A single run of the local reasoning model could not show whether its verdicts hold when the model is run again, and the first run had one case cut short by a cost budget meant for paid models. The same site A replay was run a second time on a teammate's Kaggle account with the current code. All ten verdicts matched the first run, the guardrail stepped in on the same two cases, every kept sentence cites verified evidence, and all ten cases replay exactly from the log.

## 2026-12-11 19:20 (PKT): Release gate for the attribute filters

The attribute model for person search came back from Kaggle as a bundle, but the registry refused to promote it because no evaluation existed that could judge an attribute bundle. A new gate suite scores a candidate on the PA-100K test images through the same image preparation the live search uses, and decides every attribute at the bundle's own threshold, so its numbers say what a filter such as "hat" will really keep. A bundle now reaches production only if its average attribute accuracy and F1 clear marks set against the published recipe.

## 2026-12-11 19:58 (PKT): Anomaly cascade on site A (M2)

Site A has no labelled falls or abandoned packages, so the anomaly module cannot be scored there on finding real incidents, and the team agreed to measure its false alarm load there instead and take precision and recall from the public benchmarks. Over 12 camera hours the object rule raised 10 flags, all passed to the agent, which confirmed 5 as alerts, about 0.4 per camera hour; only 3 of the 10 flags sit next to a labelled put down or pick up, so most flags have no labelled object event behind them. The fall path never fired on site A, and the fall and video anomaly models are judged on Le2i and Avenue in the same table.

## 2026-12-11 20:08 (PKT): Attribute filters in production

The attribute model for person search had been exported but not yet allowed into production. It passed its new release check on the PA-100K test images with the same scores the Kaggle export reported, which shows the live image preparation matches the one used in training, and it is now the production attribute model. Clothing such as trousers and sleeves is recognised well, a hat or a long coat less well, and boots and "holding something" poorly; the team chose to keep all of them searchable with their scores on record.

## 2026-12-11 20:34 (PKT): False frozen camera alerts

The site A replay raised 68 "camera picture frozen" alerts although every one of those cameras was showing a live scene. The check treated a picture as frozen when it changed by less than a quarter of a grey level a second, assuming sensor noise keeps live video above that, but compressed video of a quiet scene changes less: on site A almost half of all seconds fell under the old limit, while no second came near zero. The limit now sits below every live second measured, and a test shows that a truly frozen feed is still caught after video compression.

## 2026-12-11 22:12 (PKT): Clothing change Re-ID on MEVID (C2)

The second half of C2, the MEVID video benchmark, had never been run, so it was unknown how our appearance models cope with people seen on many cameras over days in different clothes. All three models were scored on the official MEVID test protocol without any MEVID training, and overall they beat the paper's best baseline that was trained on MEVID. That figure is carried by people who kept the same clothes: once the query's own outfit is removed, the right person comes first in only about one query in twenty, which is the clearest evidence yet that appearance alone cannot follow a person through a change of clothes and the face and gait channels have to carry it.

## 2026-12-11 23:29 (PKT): Outer layer proposals measured against PA-100K long coat labels

The annotation engine's outer layer task had never been checked against a gold label, so it was run on 100 public PA-100K images with a long coat and 100 without, on Sana's Kaggle GPU. The proposer named a long garment for 68 of the 100 long coats and for 5 of the 100 others, and it called a quarter of the long coats a jacket, so garment length is its main confusion; the second model accepted 5 of the 6 clearly wrong proposals, so for this attribute it is not a useful check. Label sources from public still images now use the camera:track:frame form the label schema requires, and the recorded answers were replayed against the corrected records instead of running the GPU job again.

## 2026-12-11 23:40 (PKT): Description and attribute proposals measured on RSTPReid

The search description and the two attribute tasks of the annotation engine were run on 200 public RSTPReid images on Sana's Kaggle GPU, and the recorded answers were replayed locally against records with corrected label sources. The generated descriptions share more colour and garment words with the image's own human captions than with other people's captions (word overlap is higher with its own captions for 168 of 200 images; the commit message said 84, which was the percentage), which shows they describe the right person, though overlap is only a rough proxy for quality. The second model accepted 197 of 199 outer layer proposals and 199 of 200 coverage proposals; together with the PA-100K result where it accepted 5 of 6 wrong outer layer labels, this says it agrees almost always and cannot be counted as a check on attributes.

## 2026-12-12 00:21 (PKT): The P4 retraining loop on site A, prepared for review

Phase A P4 asks for one full loop on a site: proposals, a person's review, a frozen release, one model refitted on it and the measured gain, and none of it had run. A new script samples 150 identity pairs on public site A (pieces of one track, pairs Module 2 joined into one person across cameras, and pairs spread over the upper similarity range), records Module 2's own same or different decision for each with the production bundle's thresholds, and opens a review study in the app with every pair sent to a person. Once the review is done, its second step freezes the labels into a release, refits the accept and reject thresholds on one half and tests them on the other, and records the before and after wrong identity rates as the loop's result; only the decision thresholds are refitted, because 150 pairs cannot retrain the network itself.

## 2026-12-12 15:10 (PKT): Results index brought up to date

The list of results still to come named C2 on MEVID, the open C7 reimplementation, C9 and M2, which are all recorded now. It now lists only what is truly open: M1 on site A, which waits for per clip identity truth that MEVID does not give, attribute retrieval on site A, which has no attribute labels, and the P4 loop, which waits for a person's review of 150 identity pairs.

## 2026-12-12 18:22 (PKT): Transition time error measured on site A

The trajectory table said transition times could not be scored because the second day of site A had not been processed; the store now holds both days, so the evaluation was run again. Transition times learned from 64 moves on the first day predict the 3 moves of the second day with a median error of 23 seconds, but three moves are far too few to read as accuracy, none is confirmed by GPS, and the largest error looks like a wrong identity link, which the notes now say plainly.

## 2026-12-12 19:16 (PKT): Replay reads cases from an archived event log

Site A's agent replay scored 0 of 4 because the event log was archived on 11 December after a forked chain, and replay only read the current file, so it found no records for cases closed before that. Replay now follows the archive record back to the earlier file, checks that its bytes still match the digest the new chain vouches for, and trusts a case only if all its records come before the break. All four cases replay to the same verdict and explanation; two lie before the break and count as replayed, and two lie after it and are reported as not vouched for, with the reason, instead of failing silently.

## 2026-12-12 19:16 (PKT): Avenue suite scored from the C7 open features

The Avenue anomaly suite was never scored on either site because no per frame scores existed on the laptop. A new script repeats the C7 kernel's scoring on the CPU from the object features the Kaggle run saved, writes the scores file the suite reads, and refuses to pass unless its AUC equals the kernel's; it gives 0.7861, the same as on Kaggle. The suite counts these scores as a research comparison, not as gate evidence, since they do not come from a registered bundle.

## 2026-12-12 19:59 (PKT): Proposed decisions for the site A module tasks

Three Phase A items cannot be done on site A as written: M1 needs identity truth per clip that MEVID does not give, M3 needs attribute labels site A does not have, and P3's transition times rest on only three moves. Each now has an entry in the blockers file saying what was measured instead and a proposed decision for the team to accept or change.

## 2026-12-13 00:03 (PKT): Evaluation rerun on both sites

The results table still showed older runs that scored only half the suites on each site. Both sites were evaluated again with every suite: site A now scores all nine, and its orchestrator replay counts cases from the archived log, so two of its four cases replay from a chain that vouches for them. Site B scores eight of nine; its orchestrator suite stays unscored until the reasoning agent closes its cases, since the scripted planner's cases are never counted.

## 2026-12-13 00:04 (PKT): Site replay on Kaggle from a dataset

The Kaggle site replay could only read its perception cache from earlier notebook runs, and site B's cache run is private to another account. The replay now also accepts datasets that carry the cache, the display videos and the site calibration; a shipped calibration is used as is instead of being refitted. This is how site B's agent run was submitted on the shared account.

## 2026-12-13 01:17 (PKT): Local reasoning agent on site B

Site B had no measure of the reasoning agent, because every case on the laptop was closed by the scripted stand-in. The site B replay ran on Kaggle with Qwen3-8B served locally in the run: all three escalated cases were decided by the model, every kept sentence cites verified evidence, two cases abstained, and all three replay exactly from the log. Three cases is a small sample, and the result file says so.

## 2026-12-13 18:20 (PKT): Alert centre built on the alert engine

The alert screen only listed anomaly events, so alerts about watched people, movement, measured limits and camera health never appeared, and nobody could close an alert or mark a false one. It now shows every alert the rules raise, following the approved phone design, with one tap to take an alert and a note when closing it, and new alerts pop up on every screen. Taking an event on the live wall now takes its alert too, under the name of the person signed in.

## 2026-12-13 18:20 (PKT): M1 and M3 decisions accepted for site A

Site A has no truth for who each person is in a clip and no attribute labels, so two module measures could not be made there as written. The team decided, through Tamkeen as its leader, to measure the face channel on site B and the attribute search on PA-100K instead, and the blockers file records this. It also now says what was really missing from the alert screens and that they are built.

## 2026-12-13 18:20 (PKT): Every results table names its run, and the page audit leaves a record

Most results tables did not say which run produced them, and the page audit kept its report only on the laptop, so there was no proof it had passed. A catalogue now lists every table with the command that makes it or the run it came from, and the one evaluation command per site refreshes them and writes the run id into each file. A table that cannot be produced keeps its old run id, and an id that was never recorded is said to be missing rather than invented.

## 2026-12-13 18:20 (PKT): Run ids written into the recorded tables

The new command went through every table that comes from a Kaggle or earlier local run and wrote the run id and code commit into each file and into the results index. Five older local tables and the annotation table never had a run id recorded, and they now say so. The site A tables that are made from its database still wait for the database to be started.

## 2026-12-13 19:21 (PKT): Site A tables written again under one run id

With the database running, the one command produced the site A tables again and wrote its run id into them. The occupancy check now covers the second day too, so 136 labelled clips are checked instead of 101, and 2 of them show fewer people than the labels prove were there. The path, transition and anomaly numbers did not change.

## 2026-12-13 19:39 (PKT): Page audit findings fixed, and the app made usable on a phone

The page audit of site A found that the review page opened a study holding nothing for that person, and that the studies page drew empty tables instead of saying no review exists yet. Looking at the new alert screen in a browser also showed that the menu covered half of a phone screen and that camera notices came before serious alerts, so the menu is now one row and the most severe alerts come first. Alerts also name who decided them, because two of the four on site A came from the offline script and not from the reasoning agent.

## 2026-12-13 20:33 (PKT): The app could hand out any file on its machine, now closed

While preparing a public link for the app, the part that sends the web pages was found to accept any path, so a visitor without an account could have read any file on the computer running it, keys included. It now sends only the built web app, and the stored evidence folder has the same stricter check. The link had been open for a few minutes and its own record shows only our test requests; the server had also been reachable from the local network before, so it now runs for this laptop only. The app files are also sent compressed, because the link was too slow without it.

## 2026-12-13 20:33 (PKT): Page audit passes on both sites, and old false camera alerts closed

Every page of the web app was opened as every role on site A and site B, and both came out with no findings, so checklist item A0 is met and its two records are stored with the results. The 68 frozen camera alerts on site A, raised by a wrong threshold that has since been fixed, were closed as false alarms with a note saying why. The demo accounts also got a new strong password before the app was shared.

## 2026-12-13 22:21 (PKT): Review shown in the menu for administrators

An administrator can be given pairs to review, but the Review page was listed only for annotator accounts, so the 150 waiting pairs could not be found from the menu. The page is now listed for administrators too.

## 2026-12-13 23:07 (PKT): Clips show the person they are about

On site A the boxes were measured on the full size video but drawn on half size copies, so every clip marked an empty spot, both in the review pairs and in the clips opened from a person's path. Boxes are now scaled to the copy, drawn as a thin line outside the body, and the review video is enlarged around the person, with their stored close-ups under it. One clip from each of the 12 cameras was looked at and each showed the right person.

## 2026-12-13 23:32 (PKT): "Not a person" added to the pair review

During the review of the site A pairs, one pair turned out to be a fire hydrant and a parked bicycle that the detector had taken for people, and no answer fitted it. Reviewers can now say "Not a person". Such pairs are counted as detector mistakes and are kept out of the matching scores and the retraining.

# v0.5: Mid defense, FYP-I (14 to 18 December 2026)

## 2026-12-14 13:44 (PKT): Workstation move guide, GPU model servers and frontend speed committed

The guide and scripts for moving the platform to the lab workstation existed only on the laptop, so nobody else could use them. They are now in the repository with the Docker file that runs the two local models on the GPU; the campus script takes the recording and its start time from the person running it, so no recording name is stored. The web app speed measurement of 11 December is also kept: pages load the 3D part only after the first paint, but the 3D scenes run at 13 to 30 frames per second on the laptop, below the target of 50.

## 2026-12-14 14:05 (PKT): Tests no longer depend on the laptop's time zone

GitHub ran the whole test suite on this branch for the first time and 16 tests failed. Most of them compared the site's clock with the clock of the machine running the test, which only agrees in Pakistan; they now use the site's clock, and so do the two places in the platform that still read a start time on the machine's clock. The rest were a test that looked for the old thick box, a command message hidden by colour codes, and the frontend speed table missing from the results catalogue.

## 2026-12-14 14:48 (PKT): A key pressed as a review item opens is no longer lost

A web test failed only now and then, and the cause was real: for a moment after the first item of a review appeared, the page did not listen to the keyboard yet, so an arrow key pressed in that instant was ignored and Enter then saved the choice that was still highlighted. The review and adjudication pages now listen before the item is shown. The last places that read a recording's start time on the machine's clock were corrected at the same time.

## 2026-12-15 12:24 (PKT): P4 retraining loop measured on 150 reviewed site A pairs

All 150 identity pairs of site A were reviewed by a person, so the loop could finally be closed. On the 79 pairs the reviewer called same or different, Module 2's shipped thresholds were wrong on 47 percent, mostly by calling strangers the same person; thresholds refitted on one half and tested on the other cut that to 8 percent, at the cost of abstaining on almost half the pairs. The refitted thresholds are reported but not applied to the site, which stays a team decision.

## 2026-12-15 (PKT): Decisions recorded: Kaggle for campus batch jobs, ethics, licences, second institution

Dr. Fraz agreed that batch jobs on campus footage may run on Kaggle in private datasets deleted after use; CLAUDE.md rule 3 now says so, while the live platform and agent still refuse outside model hosts on campus sites. The ethics approval covers faces, the face channel, photo search and annotation. The project is not being promoted to a product for now, so research licences are acceptable. The second institution is the generalisation test set, labelled after the mid defense with the semi-automatic and automatic pipeline. Ground truth release v1 is frozen in January 2027, and global identity linking starts on D001 and D006.

## 2026-12-15 21:45 (PKT): P3 decision accepted and P4 thresholds applied to site A with their trade-off curve

The team accepted the P3 decision, so the travel time error on site A is reported with its count of 3 moves and the travel time hint stays off in Module 2. The thresholds refitted on the 150 reviewed pairs are now Module 2's thresholds on site A, and the P4 result shows how wrong identities trade against abstentions over ten costs of a wrong identity, each point scored on pairs it was not fitted on, so the committee sees a curve with the chosen point and its interval rather than a single number. The Results page now draws such a curve above its table.

## 2026-12-15 22:37 (PKT): Agent ablations for the case suite

The agent case suite has to show what abstention and the evidence board each add, so the agent can now run in two ablated modes for evaluation only: one where "insufficient" is not offered and an unsupported verdict is kept, and one where the model never sees the evidence board and reads the raw tool output instead. The mode is written into the log with each case, so a replay always reruns a case under the mode it was decided in, and a live site always runs the normal mode.

## 2026-12-15 22:40 (PKT): Browser push for alerts through Firebase

The server could already send alerts through Firebase, but no browser could register to receive them. The Notifications page now has a "Turn on notifications" button that asks the browser for permission, starts a Firebase service worker, gets the browser's push token and registers it for the signed in person; the Firebase web settings come from a local environment file that git now ignores. Firebase only accepts a web push whose link is a full HTTPS address, so a push now links to the alert through the site's public address and carries no link without one, and a setup script gives every alert kind on a site a rule that pushes to administrators, so the acceptance can raise one alert of each kind.

## 2026-12-16 00:15 (PKT): Celeb-reID's low mAP checked and found to be a real result

The Celeb-reID suite gave the production appearance model Rank-1 0.52 but mAP 0.08, which looked like an evaluation bug. Both appearance models were scored with the suite's own code on the same split: the clothing change model, which was trained on Celeb-reID, reproduced its training record of 0.66 and 0.28 exactly, and the split itself checked out, so the protocol is right. The production model simply never saw Celeb-reID, and with a median of 38 true matches per query, mostly in other clothes, one same outfit hit lifts Rank-1 while mAP stays low; the suite keeps failing honestly.

## 2026-12-16 02:16 (PKT): Prometheus and Grafana for the live pipeline

The metrics page put camera names inside metric names, carried no model versions and needed a signed in operator, which Prometheus cannot be. It now gives labelled samples per site, camera and pipeline stage, the tier counts, the escalation rate, Module 2's thresholds and an info metric naming every model version, and Prometheus reaches it with a scrape token kept in a git ignored file. Docker compose gains Prometheus and Grafana on this machine only, with a provisioned dashboard for frame rate, latency per stage, tiers, escalation and model versions.

## 2026-12-16 02:16 (PKT): Tool to run a site's agent cases again on an intact log

Site A's replay score was held at one half because two of its cases sit in an archived log after the point where it broke. A script now opens each case of a site again with the local model, writing to the current intact chain, keeps the old case document under its own kind, and marks a replaced case so the orchestrator suite counts it as superseded instead of scoring it. The archived log is untouched, and its break detection stays covered by the event log tests.

## 2026-12-16 02:16 (PKT): Pilot scoring against the first ground truth clips

The first two dense ground truth clips could not yet be used to measure the pipeline. A scoring script runs the campus detector and tracker on every frame of each 30 second clip, which lines up one to one with the annotated frames, and reports precision and recall by visibility and for the back rows, identity consistency within the clip, agreement of the attribute model and the colour naming with the annotated attire, and a split by derived coverage level, where a level with fewer than five people is reported as insufficient.

## 2026-12-16 02:21 (PKT): V-JEPA campus normality script for the lab GPU

The V-JEPA work needed a way to run on campus classrooms without uploading footage anywhere. A new script reads the footage drive directly on the lab GPU, samples short clips inside the usable parts of CR1 to CR4 recordings from the training weeks, and keeps only frozen V-JEPA 2 feature vectors, checking that the footage folder is untouched. It then learns what normal looks like for each camera, checks that on a held-back day, and measures how far the held-out room CR5, each left-out room and the later test week sit from that normality.

## 2026-12-16 02:24 (PKT): README brought up to date, with setup with and without Docker

The README still described the October rules and status: no face channel, Kaggle for public data only, and no push or monitoring. It now gives the project status as of the week before the mid defense, the production bundles and how to read the results, and the current rules. Setup is now in two paths, with and without Docker, covering the optional PostgreSQL, local agent model and monitoring services, plus accounts, browser push and the lab workstation.

## 2026-12-16 02:28 (PKT): Agent case suite of 32 cases with a verdict sheet for two people

RQ3 needed one fixed set of agent cases, so that soundness, abstention and replay can be compared across runs. The suite holds the 14 stored events of the two public sites, 14 operator questions written from their stores, and 4 probes that the footage cannot answer: a time before any recording, and a real name, which the platform never holds. A runner plays the cases with the local model in three modes (normal, without abstention, without the evidence board), replays them from the log as the fourth run, and scores them against a blank sheet that two people fill in independently. Suite cases are kept out of the live soundness measure.

## 2026-12-16 02:55 (PKT): Pilot scoring of the pipeline on ground truth clips D001 and D006

The first two annotated SEECS clips were scored against what the pipeline sees, to learn where it fails before the full ground truth is frozen. Detection finds about 78 to 83 percent of visible people but only 10 to 48 percent of mostly hidden ones and far fewer in the back row, and identity within a clip breaks often (IDF1 0.45 to 0.52), so crowded classrooms are the main weakness. Coverage levels open and partial are reported separately, the full level has one person and is marked insufficient, and carried items and hats agree well with the annotation while colour naming does not.

## 2026-12-16 09:24 (PKT): Identity pair judge run again on 600 public pairs

The model judge for identity pairs had last been measured on 10 November, before later changes to how pairs are chosen. It was run again on Kaggle on 600 public CHIRLA pairs: it agrees with the ground truth on 62 percent of the 461 pairs that have one and accepts too many wrong proposals to be trusted alone, so identity pairs stay with people. The pair mix is now harder, since consecutive chunks of one track come first, and on the few pairs both runs share the judge answered almost identically, so the drop is reported as a change of pairs, with the older run kept beside it.

## 2026-12-16 12:20 (PKT): Case rerun refuses to store a scripted fallback

Re-running site A's cases on the laptop with Qwen3 4B failed: the model needed more than ten minutes for one answer on this CPU, so the first case timed out and the scripted planner closed it, and that stand-in replaced a real case. The real case was restored, and the rerun script now puts the old case back and stops whenever the scripted planner takes over, so a stand-in can never replace a model result. It also takes a longer per-answer timeout; the site A rerun itself moves to the lab GPU.

## 2026-12-17 01:41 (PKT): Tiled detection no longer reports one person as two boxes

Sliced inference on campus footage was splitting a person who straddles a tile border into a separate head-and-torso box and a legs box, and sometimes kept a tile fragment alongside the whole-frame box of the same person. The second case turned out to be an ordering bug: a tile fragment of a small, far person usually scores higher than the whole-frame box of that same person, so the old merge, which only dropped a fragment once a bigger box had already been kept, often ran the wrong way round and kept both. The fix drops a fragment by comparing box sizes instead of score order, and adds a step that unions two tile fragments of the same split person before the usual duplicate removal runs. On a 20 second sample of real CR1 footage this cut the count of same-frame boxes that mostly cover each other from 267 to 172 and the average boxes per frame from 27.6 to 25.6; three regression tests cover the ordering case, the union case, and the fix end to end through the tiled detector. The existing campus_gpu perception cache only stores the boxes already produced by the old merge, not the raw per-tile detections, so the fix only takes effect once a camera's cache is rebuilt.

## 2026-12-17 01:54 (PKT): Pose and the appearance embedder were quietly running on the CPU

While timing the tile-merge fix on real CR1 footage, perception ran at about a fifth of real time on the lab GPU: one hour of footage would have taken roughly four and a half hours per camera, which could not fit six cameras before the mid-defense freeze. The cause was onnxruntime-gpu failing to find a CUDA 12 and cuDNN 9 install of its own and silently falling back to the CPU for RTMPose and the CLIP-ReID appearance model, while RF-DETR, which runs through PyTorch directly, stayed on the GPU throughout; this is the known issue in `docs/WORKSTATION_SHIFT.md`, just never wired into the actual runtime code, only into the setup check. Every place that opens an onnxruntime session now borrows PyTorch's own bundled CUDA and cuDNN libraries once per process before asking onnxruntime what it can use, which needs no extra install. The same 20 second sample produced identical boxes per frame and ran in 24 seconds instead of 93, close to real time, with the fix covering RTMPose directly since it does not go through the platform's shared provider helper.

## 2026-12-17 02:30 (PKT): Escalation rate panel could read over 100 percent

The live escalation rate divided escalated cases by tier 1 events with the divisor floored at 1 instead of properly guarded, so once in a while, right after a counters reset left a stray escalated count with no matching tier 1 events yet, the ratio came out well above 1 and the Grafana panel, whose unit was already correct, showed a rate past 100 percent. The rate is now 0 whenever there have been no tier 1 events yet, instead of escalated divided by one, with two new tests covering both cases.

## 2026-12-17 02:45 (PKT): Prometheus did not scrape the campus site, and the fall gate listed itself everywhere

Prometheus only had scrape jobs for the two demo sites, so the campus site's panels in Grafana had nothing to show once it starts serving; a matching scrape job was added. Separately, every evaluation suite showed on every site's Evaluation tab regardless of what it actually measures, so the fall detection gate, which only ever scores the public Le2i benchmark and nothing from campus footage, appeared to apply to campus even though no campus fall model is promoted yet. Suites can now declare which sites they mean something for; the fall gate now declares the two demo sites only, and a suite naming no sites still shows everywhere, as before. Its false alarm rate, which had no pass mark and so no declared direction, now says lower is better, since without that the regression check would have treated a rising false alarm rate as an improvement.

## 2026-12-17 03:30 (PKT): Model quality dashboard and a Pushgateway publisher for evaluation runs

A finished evaluation run had nowhere to show up on the monitoring side: Prometheus only scrapes a running server, and an evaluation run is a one-off, often from the command line with no server to scrape. `parallax eval run` now takes `--pushgateway <url>` to push the run's pass or fail per suite, its regression count, every reported metric and the run id and commit to a Prometheus Pushgateway; the web Evaluation tab does the same automatically when a site sets `eval_pushgateway_url`. A new Grafana dashboard, "Parallax model quality", reads it: suites passing and failing, release gates passing, regressions since the pinned baseline, every suite and metric from the most recent push per site, and which suites are currently regressed, with a note that a suite's regression count only means something once it has run more than once against a pinned bundle version, which for a freshly staged site such as campus_gpu is not yet the case. Compose gains a Pushgateway service and Prometheus a matching scrape job.

Separately, the agent soundness report for the public demo site 'campus' was found to report evidential soundness only after the guardrail, unlike the site A and site B reports, which already show the sentences the model proposed before the guardrail stripped any beside the sentences kept after; its source run is not kept locally, so a note now says plainly that the before and after breakdown cannot be reconstructed for that report without running it again, rather than leaving the gap unexplained.

## 2026-12-17 04:10 (PKT): A quick window cache never ran the face channel

A perception cache built for a time window, the script this session used to stage the campus run, never ran the face or SigLIP channels at all: only the full Kaggle-style cache build did. On a campus site this meant every window cache showed zero faces for everyone, whatever the site's face weight was set to, since there was simply no face record to weigh, not because the channel was off. The window script now takes a `--channels` option and runs the same per-track lookback and packing the full build already used, pulled into one shared function so the two no longer keep their own copies of it. The face channel is allowed on campus footage built here, since it is Module 2's approved identity channel (6 December decision) and a cache is always built where its footage is allowed to be; it was not turned on for the six-camera run already under way this session, since restarting it to add the channel would have cost the hours already spent, so that cache still has no face data and a later rebuild is needed to measure it on campus.

## 2026-12-17 04:35 (PKT): Search by photo now works on a site that replays a perception cache

Any site whose live pipeline replays a perception cache, which includes every real site today, gives Module 2's embedder to the search module as a CachedEmbedder, which only replays vectors already in the cache and refused every photo search with "the appearance model cannot embed a new photo on this site". A fresh query photo still needs embedding, so the search module now builds, once, a live instance of the exact bundle version the cache itself was built with, and uses that only to embed the uploaded photo; the stored tracklets it is compared against still come from the cache, so both sides stay in the same vector space. This is what was meant by "enable photo search on campus_gpu", and the same fix applies to every cache-replay site, not only campus.

## 2026-12-17 04:55 (PKT): Notifications reachable in one click from the account menu

Turning on push and choosing which alerts reach you lives at Profile, Notifications, but the account menu only ever linked to the Profile page itself, so reaching Notifications meant opening Profile first and finding its own link from there. The account menu now links to Notifications directly, beside Profile and access.

## 2026-12-17 05:40 (PKT): UG corridor whole-day occupancy script staged, ready to run after the main GPU job

Addendum item 3 asked for a whole-day occupancy picture of the UG corridor at 0.5 fps, detection and tracking only, with no identities or descriptions. A new script builds the site file for the 124 motion-triggered clips copied from the share for 17 September (each clip's own file name already gives its true start time, the same way the six-camera site's UG entries do), and a second script runs detection and tracking over them with no appearance embedder and no pose model, bucketing person counts into a time series, picking the busiest buckets, and building a per-camera position heatmap, with every field in the report labelled counts, not identities. Both scripts are checked on a two-clip slice and read correctly; the full day waits for the six-camera main run to finish, per the plan's own GPU ordering, since both would otherwise compete for the same card.

## 2026-12-17 07:35 (PKT): CR2's 18 September recording, read by a person, not guessed

Addendum item 2 asked for a second CR2 recording from 18 September, since the timetable puts the
same class in CR2 on both days, so identities could be linked across days. CR2's 18 September
files have no entry in the clock resolver and on-screen clock OCR on them read inconsistently
across repeated attempts, so the earlier session left this undone rather than risk a wrong
timestamp. A person then opened one of the 15 files in a player and read its on-screen clock
directly, which is now recorded in the clock resolver the same way every other manually read file
on this project is, and added to campus_gpu.yaml as a second CR2 entry. It covers only the middle
part of the class period, not the whole thing, so any cross-day link it produces is proposed only
and is labelled not measured for accuracy.

## 2026-12-17 08:45 (PKT): A model assisted shortlist for global identity linking on D001 and D006

Global identity linking across the two ground truth clips, D001 and D006, needed a shortlist so a
person reviewing it is not stuck comparing every one of the 46 by 45 possible pairs by eye. The
new script embeds each annotated local id's own boxes with the production appearance model and
scores every cross-clip pair, but neither a flat similarity cutoff nor each person's own best few
matches gave a useful shortlist on this pair: the scores for two clips with no shared student
section spread smoothly with no clear cutoff, and a per-person shortlist ended up touching nearly
everyone. A fixed, whole-matrix top 15 is what actually stays short regardless of how many people
are in the clips, each one carrying its percentile rank among every pair compared as a plain
descriptive number rather than a claim of a real match. A natural-gap statistical check was tried
and dropped: even pure noise at this matrix size reads as a gap by the same test, which would have
been a false reassurance, not a real one. The timetable shows D001 and D006 are different course
sections on different days, so the note on every candidate says plainly that no shared student
cohort is expected, and a match found is more likely a staff member or a false positive than a
classmate. Everyone with no candidate in the shortlist gets the open-set default instead. The
output goes to the gitignored work area, never into the committed, header-only sheet templates.

## 2026-12-17 11:30 (PKT): CR2 cross-day candidate links, 17 against 18 September

Addendum item 2 was the CR2 cross-day link itself, now that its 18 September recording's start
time is known by hand. A new perception cache was built for just that one file, scoped through a
small, separate, gitignored site config so the already-finished six-camera job never had to be
touched or rerun. The first pass compared every raw tracker id from both days and came back with
over twenty thousand on each side, far more than a classroom of a few dozen people could produce;
a check showed about three in four of those ids were held for only a single frame, brief flickers
and partial detections rather than people worth comparing. A minimum-duration filter (held for at
least 5 seconds) brought that down to a few thousand real tracklets per day, and the same bounded,
whole-matrix top 15 approach used for the D001/D006 shortlist produced 15 candidate cross-day
links, with similarity scores from 0.972 to 0.985 and each one's percentile rank among every pair
compared. As the addendum asked, this count is reported as proposed candidates only, not measured
for accuracy: no ground truth exists for either recording, the 18 September file only covers the
middle part of its class period, and every row is a lead for a person to check by eye, never a
reported identity count. Output goes to the gitignored work area.

## 2026-12-17 12:15 (PKT): Campus sites moved off the SQLite stand-in onto the running PostgreSQL

A reported login bug (a password that worked once stopped working on a later run) traced back to
where accounts live: a store's accounts belong to whichever site is listed first when the server
is started, and campus_gpu's own site file still pointed at its own local SQLite file while
meva_a and chirla already pointed at the PostgreSQL instance already running on the lab
workstation. Serving campus_gpu on its own, or in a different order, meant signing in against a
different, often empty accounts table each time, with no connection to the sign-ins made before.
campus_gpu.yaml, campus_real.yaml and campus_real_live.yaml now point at the same PostgreSQL
instance as the two public sites, kept apart only by site_id, the separation the store already
supports; the SQLite stand-in line is removed from all three. Postgres already held real
campus_gpu history, 1603 rows, from an earlier run that happened to set the database by hand, so
switching the site file back to it resumed that history instead of starting over. The health
check now reports no stand-ins at all for campus_gpu. These are gitignored site files, so this
is a local change on the lab workstation, not a commit.

## 2026-12-17 12:30 (PKT): The live wall was looping only its first five minutes

A separate report, that alerts on the live wall never change, traced to the site file's replay
window: the six-camera cache covers the full hour, 09:30 to 10:30, but campus_gpu.yaml told the
live pipeline to play only seconds 0 to 300 of it, on loop, since that value was never updated
once the run grew from a short sample to the full hour. The wall was therefore replaying the
same five minutes, with the same events and the same alerts, forever, which is exactly what a
person watching it would describe as "still the same". The window is now set to the cache's own
full range, so the replay reaches later moments too, including the class-change around minute 30
that the D001 and D002 ground truth clips sit in. Gitignored site file, no commit.

## 2026-12-17 12:40 (PKT): A camera opened full screen now shows readable, hoverable boxes

The live wall's tiles bake each box and its label straight onto the small video frame before it
is sent to the browser, so in a full classroom the text shrinks below readable size and no
amount of zooming the page helps, since the text itself is already a handful of blurry pixels.
Clicking a camera's tile now opens its own page, which asks the server for the same frame at a
larger size with no box drawn on it, and draws its own boxes, ids and labels on top from the
live tracking data the wall already receives, so they stay sharp at any size and a true full
screen button makes them larger still. Hovering a box now shows that person's search attributes,
read from the same identity record the search page uses. A regression test checks that the new
raw frame endpoint answers with the larger frame, its true size, and the same "not ready yet" or
"unknown camera" answers the existing snapshot endpoint already gave.

## 2026-12-17 13:10 (PKT): UG corridor whole day occupancy report (addendum item 3)

Ran scripts/ug_occupancy_report.py over the whole 17 September day of the UG corridor camera,
counting and bucketing people over time with no identity channel involved, since this is a
headcount report, not a re-identification one. 6,749 frames and 10,223 person boxes over a 5,051
second run; the busiest minute bucket reached 204 people. A smoke test now runs the same script on
the synthetic demo footage and checks the report's shape (bucket counts are non-negative, the
busiest list is sorted and a subset of the full series, the heatmap cells sum to the box total),
plus that it refuses to write its report inside the footage root. This script has no model to gate
and is not part of the live pipeline's own metrics, so it is not added to the Grafana dashboards:
neither one tracks test coverage, and inventing a panel for a one-off report would not fit either.

## 2026-12-17 13:20 (PKT): Two data problems on the running campus_gpu site, found and fixed

A report that the live wall kept showing a stale camera and that identities, cases and alerts
looked duplicated traced to one camera, CR1: its stored tracklets mixed the correct replay of 17
September with 252 leftover tracklets from an unrelated session recorded on 18 September, a
different time of day entirely. The two never overlap in time, so the leftover rows were deleted
from the store, by site and camera, leaving CR1 with the same clean single session every other
camera already had. This was a database cleanup only; the footage itself was never touched.

Separately, the Classes page was calling every present student both late and an early exit for a
class still being replayed, because the first and last sighting of each person were compared
against the whole class period even when the footage had not reached its start or its end yet. A
person seen only in the first two minutes of a ninety minute window was being read as someone who
walked out eighty eight minutes early. Late arrivals and early exits are now reported only once
the stored data actually reaches the part of the class each one depends on; before that, the page
says "not yet known" instead of a wrong number. A regression test models a class whose footage
stops a few minutes in and checks that early exits wait while late arrivals, which the same short
clip can already prove, do not.

Checked separately: the attire analysis page's "no data" is not a bug to patch today. The vision
model proposals that would feed it (495 clothing coverage labels from an earlier annotation run)
exist on disk, but that run used a different cut of CR1's footage than the one the live site now
plays, so its tracklet ids do not line up with today's tracklets; forcing a match would risk
tagging the wrong person's attire, which the project's own rule against overwriting ground truth
exists to prevent. The real fix is to rerun the attribute annotation on the footage the live site
actually uses, which needs a reachable vision model server and is left for its own session.

## 2026-12-17 14:40 (PKT): The Model quality dashboard and the eval pipeline were not actually linked

Sana's new verdict page and dashboard (branch eval-pipeline, pulled in as three commits that
touched nothing this session had changed) query pass marks and reviewer verdicts that only
`scripts/eval_publish.py`, a script a person runs by hand, ever published. `parallax eval run
--pushgateway`, the one path wired into the platform and the CLI, only ever emitted the older,
simpler metrics, so a real eval run on the platform never actually populated the new dashboard's
panels or its alert rules; someone had to remember to also run the script afterwards. Moved the
richer publishing (pass marks, reviewer verdicts from configs/eval_verdicts.yaml, suite state, the
scored timestamp) into parallax.pipelines.evaluation.pushgateway itself, the module the CLI
already calls, so a normal `parallax eval run --pushgateway <url>` now feeds the dashboard and its
alerts directly; `eval_publish.py` is now a thin wrapper around the same function, kept only for a
report that was never pushed at the time it ran. Also changed the Pushgateway push to one group
per suite instead of one for the whole site, so a suite left out of a run (skipped, or a different
suite selection) keeps its last published numbers instead of having them erased. Also fixed the
attire analysis page: it only showed its friendly empty state when there were zero reports, so a
site with real but entirely untagged reports (every strata at zero, as on campus_gpu) fell through
to a noisy all-zero trend table instead; it now also treats "every report has zero labelled
tracklets" as empty and explains why, with a link to the Label page.

## 2026-12-17 14:55 (PKT): Four frontend fixes from a round of live-site feedback

The camera filter in the header only ever worked on the Live Wall and Alerts pages; Search, Events
and Photo search each kept their own separate, page-local camera choice that the header's filter
never touched. Cases and People were already wired to it correctly. The other three now follow it
too, while still letting a person change the camera just for that one page afterwards. The "Ask the
agent" example questions included one about a library camera, which this site has never had (its
six cameras are five classrooms and one corridor); the examples are now generic, with one extra
example built from whichever camera on the actual site looks like a corridor, stairs or gate, if
any does. The description search page's own example text had the same problem in a different way:
it read "woman in a white shalwar kameez", which implied the search understands sex, when the
attribute model behind it (by design) carries no sex or age attribute at all, so a word for either
is simply never matched against anything; the placeholder no longer implies it does, and a small
note now says so directly next to the search box.

## 2026-12-17 15:05 (PKT): Root cause of the impossible cross-room trajectories on campus_gpu

A person's trajectory page showed them moving between three different classrooms inside two
minutes, and one identity's sightings mixed several visibly different people of different genders.
Two real gaps, not one bug: campus_gpu has never been site-calibrated (every one of its 5624
tracklets carries a gt_identity key with no value, confirmed by a direct query), so Module 2 is
matching on the appearance bundle's generic CHIRLA thresholds instead of anything tuned to this
site; and campus_gpu's site file had no spatial section at all, so no camera-to-camera walking
time ever blocked a same-moment move between two non-adjacent rooms. Site calibration needs ground
truth this site does not have yet and is its own task. As an immediate stopgap, added a hand
authored, deliberately conservative transit table (a flat 12 second floor between every pair of
this site's six cameras, runs/calibration/campus_gpu_transitions_manual.json, both files kept out
of git as usual for a site's own data) and wired it into campus_gpu.yaml's new spatial section.
This only blocks the clearest case, a same-moment or near-instant jump between two cameras; it is
not a fix for the underlying calibration gap and is written up as a stopgap, not a result. Needs a
restart of parallax serve to take effect, since site config is read once at startup.

## 2026-12-17 18:00 (PKT): Charts in place of dense prose on the evidence board and admin pages

Several screens only had numbers as a sentence or a plain table, which is harder to scan than it
needs to be. A claim on the evidence board can now carry structured data behind its text (so far,
the sightings behind a trajectory claim), and the case view draws that as a row of labelled stops
in time order instead of one long run-on sentence. The audit log page now opens with a small bar
breakdown of what kinds of records are in the current filtered page before the row-by-row detail.
The training page's result tables and model cards now show an inline bar next to any ratio value
(0 to 1), and a result table that declares a chart gets a small plot above it. The classes page's
teacher activity table now says plainly that it records observed posture and action, not teaching
quality, so it is not misread as a judgement. The shared chart pieces moved into
frontend/src/components/charts.tsx so the results page and these other screens draw from the same
place instead of each building its own.

## 2026-12-17 18:40 (PKT): Real coverage numbers, edge case tests, and two defects they found

A coverage figure from earlier today turned out to be measured with two stale exclusion flags
left over from an earlier step, which hid that admin_routes.py and alert_routes.py were already
well tested (86 percent, not 30 and 36). The real gaps were pipeline_routes.py and
annotate_cmd.py, each now carries new tests for its error paths (a second job refused while one
runs, a failed job recorded with its error, CVAT not configured or unreachable, a weak password,
a missing answer file, an unknown queue), raising them from 51 to 81 percent and 32 to 50 percent.
Frontend coverage tooling did not exist before today; it does now, with a measured baseline.
Chasing down why one pipeline test kept failing only when run with another led to a real bug: a
background job's status could read "done" before its own log entry existed, because the code
wrote the status before the log line instead of after. A second, unrelated failure that only
showed up in the full suite turned out to be a test that depended on this machine's real .env
file never having been loaded yet by an earlier test, which is now handled explicitly rather than
assumed away. Both are written up in the defect log, and the test plan and traceability matrix
now carry the corrected figures instead of the earlier wrong ones.

## 2026-12-17 19:55 (PKT): 3D site map deferred for the mid defense demo

Decided to keep tomorrow's demo to the screens that are ready, and hold the 3D floor plan of
SEECS for after the mid defense. The nav entry and the route are gone, the camera page's link to
it and the public home page's live view button now go to the live wall instead, and the two
tests that exercised the 3D page are removed or trimmed. The 3D page's own code is untouched, so
bringing it back later is one line in the route table and one in the nav list, not a rewrite.

## 2026-12-18 (PKT): CI failures traced to two unpinned dependencies releasing breaking versions

CI on main had gone red overnight with no code change of ours involved: five tests failed in both
the plain and the PostgreSQL job. The tokenizers library released a new major version that removed
the padding methods the search module calls, and the CPU build of PyTorch moved to a release whose
TorchScript support the training wrap step depends on no longer works, and both packages were
installed with no upper bound, so CI quietly picked up the new releases the moment they appeared.
Both are now capped below the breaking release in pyproject.toml and in the workflow's own explicit
torch install, which keeps CI on the same versions already proven to work on the lab workstation.

## 2026-12-18 (PKT): The 14-15 December Kaggle exception for campus batch jobs is withdrawn

The team decided that campus data (SEECS) is processed and trained only on the lab GPU workstation
from now on, never on Kaggle or Hugging Face, which stay public data only; this withdraws the 14
and 15 December decision that had allowed campus batch jobs on Kaggle in a private, deleted dataset.
CLAUDE.md's rule 3 and its 15 December decision line, the README's rules summary, the test plan's
environment table and the mid-defence drafting material (the architecture diagram's Kaggle box, the
SRS and SDS talking points, and the V-JEPA note in the defense notes) are updated to say so. Places
that already only ever meant the public demo site named `campus` (CHIRLA and Avenue footage), such
as `docs/OPERATING.md` and `docs/PROGRESS.md`, were checked and left alone, since public data on
Kaggle was never the problem.

## 2026-12-18 (PKT): Traceability summary recomputed from its own rows

The traceability matrix's summary line (74 Tested, 15 Partial, 7 Planned) did not match a direct
count of its own 96 rows, which actually give 79 Tested, 9 Partial and 8 Planned. The summary is
corrected to the real count, the test plan's copy of the same numbers is brought in line with it,
and the NFR-SEC-2 row's description, which still cited the now-withdrawn Kaggle exception for
campus batch jobs, is updated to match today's rule.

## 2026-12-18 (PKT): Monitoring runs end to end natively, Pushgateway and the verdict page included

The monitoring stack only ever ran in Docker, which is not available on this machine, so Prometheus
and Grafana already had a native fallback but the Pushgateway and the reviewer-verdict page did not,
and the native Prometheus config was stale: it was missing the campus_gpu scrape job Prometheus
already had in the Docker config, and the Pushgateway job that lets an evaluation run's numbers
reach Grafana at all. Separately, `docker-compose.yml` defined the pushgateway service twice, a
leftover duplicate key that would have silently taken whichever definition came last. The lab kit's
native template is fixed to match the Docker config, the duplicate service is removed, and
`Start-Pushgateway`, `Start-VerdictPage` and a new `Start-EvalMonitoring` that starts all four pieces
and prints their URLs are added to `lab_env.ps1` (kept outside the repository, since it is the lab
PC's own operational kit). All four endpoints (Prometheus, Grafana, Pushgateway, the verdict page)
were started and confirmed answering on this machine; the three site targets in Prometheus still
read down with a 401, because the `parallax serve` process already running since yesterday was
started before today's metrics token was wired in, which only a restart can fix, and that restart is
already planned for later today once main is updated.

## 2026-12-18 (PKT): Sightings on the People and Identity pages now count visits, not tracklets

The "Sightings" figure on the People list and the Identity page came straight from the identity's
stored tracklet count, but a long stay on one camera is cut into several tracklets by the tracker,
so one real visit could already read as two or three sightings. The API now also returns a
`visits` count, computed from the identity's stored time intervals by merging tracklets on the same
camera that are close enough together in time (the same gap the dwell-time analytic already uses),
and both pages show that instead. Checked separately: the People and Search pages do not in fact
duplicate an untracked or unidentified tracklet, since each one that was never matched to an
identity already shows as itself, once; what looked like a possible duplicate is the expected limit
of not knowing two separate glimpses are the same person.

## 2026-12-18 (PKT): Module 2 numbers for campus_gpu, read only, no refitting

Wrote `scripts/reid_site_report.py`, a small read-only script that counts tracklets and identities
straight from the store for one site, without ever opening a frame, a crop or a per-person row,
so it is safe to run on real campus footage. On campus_gpu it found 16709 tracklets decided, 14159
known, 72 unknown, 2478 ambiguous (an unknown rate of 0.004), and 95 identities, one of them still
provisional. The report states plainly that campus_gpu has not been calibrated on its own labelled
pairs, so these counts run on the appearance bundle's generic thresholds, and that the 12 second
flat transit floor between cameras is a hand-authored stopgap rather than a fitted prior; nothing
was refit to produce these numbers, and they are not measured against ground truth.

## 2026-12-18 (PKT): Which Module 1 rules fire on the campus_gpu six camera run

Wrote `scripts/anomaly_rule_report.py` and `results/m1_anomaly_rules_campus_gpu.json`, counting
the stored events of the six camera campus_gpu run by rule, camera, footage time and duration,
with the object class for abandoned-object events, all read from event schema fields rather than
any frame or crop. The left-object rule fired 65 times across five of the six cameras and the fall
rule once; there is no dwell rule in Module 1 today, dwell is a zone analytic on the activity log,
not an alert, so it cannot be ranked against the others. Campus_gpu has no labelled fall or left
object activity file, so this is a count of what fired, not a precision or recall figure.

## 2026-12-18 (PKT): The opened camera's boxes now give every person their own colour

The opened camera page already drew one box per person, readable at any size, with attributes on
hover, but every known person's box was the one accent colour, so a crowded room looked like a
single colour wearing many labels rather than the distinct per-track colouring the ground truth
clips use. Each box is now coloured from a stable hash of its id, kept thin so the view still
reads as the room and not the boxes, with the id's own colour carried into its label text.

## 2026-12-18 (PKT): The cross-camera flows panel hides itself on a one-camera site

The Analytics page's "moves between cameras" panel and tile always rendered, even on a site with
only one camera, where a move from one camera to another cannot exist and the panel could only
ever say so was empty. Both now show only when the site's camera list has more than one camera.
Fixed a stale test fixture at the same time: the mocked camera list for the test site had one
entry even though its flow rows and site metadata already describe two cameras, which would have
made the new panel disappear under the existing test; the fixture now lists both.

## 2026-12-18 (PKT): Demo script no longer walks a page that is not in the demo build

`docs/DEMO_SCRIPT.md` still told the presenter to open "Monitor, Site in 3D" and to demonstrate
phone push, but the 3D monitor page was deferred out of the mid defence build on 17 December and
phone push is out of scope for this defence. Both steps are removed; the landing page step now
describes what it actually does (the hero animation, then the live view), and the live wall step
gained the one sentence that used to live on the removed 3D step, that a camera's tile opens its
own page.

## 2026-12-18 (PKT): A run order for the mid defence, commands and fallback per step

Wrote `docs/DEMO_RUN_ORDER.md`: the exact PowerShell commands to bring up PostgreSQL, the lab GPU
reasoning model, the platform with all three sites, and native monitoring, then a click path
through the five areas on real data with a stated fallback for every step that depends on a cache
still filling or a model still answering. It does not mention the second institution, and it does
not walk the deferred 3D monitor page or phone push, which `docs/DEMO_SCRIPT.md` was also fixed to
drop today.

## 2026-12-18 (PKT): Two CI failures from the per-id colour and the new anomaly report

CI caught two real problems the local run before pushing had missed. First, the per-id colour on
the camera overlay wrote a computed `hsl(...)` value straight into the component, which breaks the
rule that every colour lives in `theme/themes.css` and nowhere else, so a theme switch always
reaches every colour at once; fixed by adding a fixed eight-colour track palette to that file and
having the component pick an index into it, never a colour value. Second, the new
`results/m1_anomaly_rules_campus_gpu.json` was never added to `configs/results.yaml`, which the
suite checks on every commit so a results table is never silently left out of the catalogue; added.

## 2026-12-18 (PKT): Hero button contrast on the landing page, ink theme

The landing page's hero section always sits on a dark backdrop, but the two secondary buttons
in it ("Request access" and "How it works") picked up the generic button text colour, which is
tuned for the page's own surface instead of the hero's. In the ink theme the page surface is
light and the hero is dark, so that colour resolved to near black text on a near black
background, making both buttons unreadable. They now take their colour and border from the
hero's own tokens, which stay legible on the hero in every theme; the contrast checker and the
no-literal-colour UI test both still pass.

## 2026-12-18 (PKT): Narrowed the hero button fix, dropped a specific Ask example

The first pass at the hero button contrast fix went too far: it also changed "Request access",
which keeps its own light background and already had the right dark text, so the fix made that
button unreadable instead of the one it was meant for. Narrowed the change to the one button with
no background of its own ("How it works"). Separately, the Ask page's example questions included
one built from a specific corridor camera on the current site; removed it, so the examples shown
are always the same three generic ones, naming no real location.

## 2026-12-18 (PKT): Identity page stopped mislabelling D-15 as normal, and a black replay stage explained

Two reports on the same identity page. First, a near-instant handoff between two cameras was
captioned "the cameras overlap", but this project's cameras never overlap on any site; the page
was asserting a fact about the site layout it never actually checked, which hid the real D-15
defect (physically impossible cross-room moves) behind a false explanation. It now says plainly
that the move was faster than two different cameras allow and marks it as flagged, with no claim
about why. Second, re-ran the aggregate, read-only count behind D-15 against campus_gpu's current
stored data (tracklet-level fields only, camera ids and timestamps, no frame, crop or per-person
row opened): of 729 cross-camera moves, 148 are still faster than the site's own 12 second stopgap
floor allows, so the 2026-12-17 stopgap is not preventing these in the data already stored, only
in assignments made after a site's `parallax serve` restart going forward; which existing moves
predate that stopgap, versus being produced after it with the floor somehow not applied, is not
yet separated out, and is now the open follow-up on D-15 rather than a closed defect. Separately,
the replay page's 3D stage renders nothing at all for a site with no camera positions and no floor
plan, which campus_gpu is, so the stage was a plain black rectangle with no explanation; it now
shows the same "no camera positions or floor plan yet" note the flat, no-WebGL fallback already
had, instead of silently rendering an empty scene.

## 2026-12-18 (PKT): D-15 actually fixed on campus_gpu, and photo search no longer repeats a person

Two more fixes asked for directly. First, D-15: wrote `scripts/reid_fix_impossible_moves.py`,
which finds, from tracklet fields only (camera ids, timestamps, global ids, never a frame or a
crop), every identity whose own stored moves already break the site's transit floor, and demotes
the smaller side of the split back to ambiguous rather than inventing a new identity for it,
since only a real consolidation pass with the real embeddings can decide where it belongs. A dry
run first showed the split sizes were small and one sided (such as 115 kept against 9 demoted, or
104 against 8), not the algorithm fragmenting identities apart, so it was applied: 64 of 103
campus_gpu identities were split, 327 tracklets of 16862 demoted to ambiguous, and the same
aggregate check that found 148 impossible moves now finds zero. `docs/DEFECT_LOG.md`'s D-15 row
is updated to closed with this script and these numbers. A re-run of `reid_site_report.py`
afterwards shows ambiguous at 10165 of 16862 tracklets, far higher than an earlier count of 2478
taken before today's full reprocessing; that shift is from today's reprocessing itself (the
uncalibrated, generic appearance thresholds erring toward ambiguous), not from this script, whose
own 327 is a small part of it. Outfit, gait and face profiles on the kept identities are left
exactly as they were, since correcting those needs the real embeddings this script never touches;
this is written up as a known, bounded limit of the repair, not hidden.

Second, photo search (Module 3's search by example) returned one row per matching tracklet, so a
person seen on several cameras in the search window could fill most of the results and push other
people out, the same bug the text search already had a fix for. `image_query.py`'s `search` now
groups results by `module2_id` the same way the text search already does, keeping each person's
best scoring row and listing the rest under `other_sightings`. The fixture test for this endpoint
had, without comment, relied on the old behaviour (five tracklets from three people expected as
five separate rows); corrected it to expect three rows and added a test that a person seen five
times in the window still produces exactly one row.

## 2026-12-18 (PKT): Accounts reset to one demo account per role

At the project owner's direction, every existing account (`admin02`, `demoann`, `demoview`,
`demoop`, `demoadm`, `adm01`) was deleted and replaced with exactly six accounts, one per
platform role (`demo-viewer`, `demo-operator`, `demo-annotator`, `demo-adjudicator`,
`demo-site-admin`, `demo-admin`), each holding only its own named role, all on the same password.
Login was checked for every account afterwards.

## 2026-12-18 (PKT): Replay plays the real clip when there is no 3D model

The replay page's flat, no-WebGL fallback already explained that a site with no camera positions
and no floor plan has nothing to draw from above; the 3D stage now shown for the same case (added
earlier today) only repeated that same explanation while the playhead was between cameras, and
otherwise left a plain still frame with nothing happening. It now plays the real clip of whichever
sighting the playhead is currently on, muted and looped since the footage-time slider can move
faster or slower than the clip's own length, falling back to the same explanatory note only for
the moments the identity is between cameras.

## 2026-12-18 (PKT): Replay's clip stage used the wrong, site-wide check, and watch clip floated over it

The clip stage added earlier today only switched on when the whole site had no camera with a
ground path, which missed the ordinary case: a site where some cameras are modelled and some are
not, where the earlier fix still showed a bare 3D scene with nothing drawn for a sighting on an
unmodelled camera. Each sighting already carries its own `ground_path`, which is the signal the
page's own text next to each sighting already reads; the stage now uses that per-sighting signal
instead of a whole-site one. Separately, clicking "Watch clip" in the sightings list opened a
floating lightbox over the stage, including over a stage that was itself already playing a clip;
it now plays inside the stage in the same place, with a "Back to the trajectory" button, and
playing, scrubbing or jumping to a sighting from the list returns to the trajectory automatically.

## 2026-12-18 (PKT): Hid the replay page for the demo

The replay page's own entry points, a link on the identity page and a route, stayed exposed even
though the page underneath was still rough for a live demo. The link on the identity page and the
route to the page are removed, and the one place elsewhere that pointed at it (a case's linked
trajectory) now points at the plain identity page instead. The page's own code is untouched, so
bringing it back later is one line in the route table and one on the identity page, not a rewrite.
The one test that exercised the page is removed along with it, the same way the earlier 3D site
map deferral was handled.

## 2026-12-18 (PKT): Dropped stale anomaly events whose window no camera ever recorded (D-23)

An abandoned-object alert's "Watch clip" button said no recording of CR3 covered that time, and
checking it was correct: that alert's own stored end time fell about thirty minutes after CR3's
only recording of the day ends. Checked in aggregate, by camera id and timestamp only, this
turned out to affect 343 of campus_gpu's 400 stored fall and abandoned-object events, spread
across nearly every camera, not just this one alert. These are leftovers from an earlier
processing run, made before this week's footage and camera-config edits, that were never
cleared before the site was reprocessed; they point at a time nothing was ever recorded on that
camera, so a clip for them can never exist. `scripts/anomaly_drop_stale_events.py` finds exactly
these events by comparing each one's window against its own camera's real recording sessions,
with the same tolerance the clip player itself uses, and drops them along with the 230 alerts
that named them; a dry run and the applied run agreed exactly, and the same check afterward
found zero left. The held-out sites (meva_a, chirla) were checked the same way and had none.

## 2026-12-18 (PKT): Hid the admin Evaluation tab for the demo

Removed the "Evaluation" entry from the admin rail, its route and the old `/admin/eval`
redirect that pointed at it, the same way the replay page was hidden earlier today: the page's
own code is untouched, so it is one nav entry and one route away from coming back.

# v0.6: Live campus demo (21 December 2026 onward)

## 2026-12-21 (PKT): Restored the replay page, and found and fixed why D-15 kept coming back

The mid defence is postponed, which gives room to properly fix the pages deferred for it instead
of just hiding them. Restored "Replay this path on the site" (its link on the identity page, its
route and the case page's link into it, all reversing the 18 December hide). Before calling it
fixed, re-ran the same aggregate check that found D-15 (impossible cross-room trajectories) in
the first place, since that is exactly what this page shows, and it had come back worse than
before: 79 identities and 1142 tracklets now, against 64 and 327 on 18 December. The earlier fix
had only cleared the data of the day; the actual cause was that an identity's document keeps only
its most recent 200 sightings, to bound its size, and every restart of the live pipeline rebuilt
the trajectory feasibility check from that capped document, so an identity with more sightings
than that silently lost protection for its older ones. Fixed in the re-identification module,
which now rebuilds an identity's full sighting history from its own stored tracklets on every
restart instead of from the capped document, with a test that fails without the fix. The stopgap
script was re-run to clear what had already gone wrong; the next restart should not reopen it.
The admin "Site in 3D" page stays hidden: it needs real camera positions and a measured floor
plan for SEECS, which do not exist yet, and nothing about its own code is broken.

## 2026-12-21 (PKT): Found and fixed a camera-code bug while indexing the full campus footage share

With the mid defence postponed, started indexing the complete SEECS footage share (read only,
over the network, about 5,468 videos and 2.48 terabytes) instead of the small subset used so far,
so the footage index can support the next phase of work (self-supervised pretraining, wiring in
the two entrance cameras, fine-tuning without ground truth). The first full run's summary listed
an eleventh camera code with no location, which should not exist: the share has ten real cameras.
The cause was a stray top-level folder holding one week's footage (23 to 30 November) for every
camera, filed under that week's own export folder instead of inside each camera's own folder as
every other week was. Because camera codes are assigned in order over top-level folder names,
this bogus eleventh folder shifted every real camera's code by one position, which would have
silently broken anything keyed by camera code later: clock offsets, floor-plan camera ids, the
room held out for self-supervised evaluation, entrance-camera wiring. Fixed in the footage indexer,
which now recognises this kind of pass-through export folder and re-homes its files to the real
camera folder they belong to, matching subfolder names; two subfolders (the entrance cameras)
needed an explicit, human-written alias because they dropped a name prefix used everywhere else,
rather than being matched by guesswork that could merge two different cameras. Re-ran the full
index afterward and confirmed all ten documented camera codes now map to exactly one real camera
each, with no stray code and no misfiled video.

## 2026-12-21 (PKT): Wired the two entrance cameras into the campus GPU site

So a person's path can be followed from a classroom out of the building instead of stopping at
the classroom door, added the two entrance cameras (Entrance A and Entrance B, camera codes F08
and F09 in the corrected footage index) to the campus GPU site file, alongside the five classroom
cameras and the ground-floor corridor already there. Wrote a small, reusable script
(`scripts/extract_campus_clip.py`) that cuts a chosen time window out of one or more footage
files and joins them with ffmpeg stream copy, the same read-only, snapshot-checked method the
existing camera clips were built with, and used it to cut both entrances to the same 09:30 to
10:30 window on 17 September already used by the classroom cameras. Neither entrance's clock has
been checked on screen yet, so both start with a zero offset until that check is made, the same
way every other new camera starts. The site file loads and plans correctly with the two cameras
added; no restart has been done on the workstation yet to see their boxes on the live wall.

## 2026-12-21 (PKT): Found why the admin Evaluation tab's gates did not run, and restored it

The Evaluation tab had been hidden for the demo on 18 December. Asked why, the answer was that
its gates did not run properly, so this was fixed rather than simply brought back. Running the
same evaluation the page runs, directly, showed the companion prior gate suite failing every
single time with "strict models mode is on", even though that suite's own synthetic scenario
intentionally uses several stand-in models on purpose (ground truth boxes and keypoints instead
of a detector and pose model, and so on) and is meant to be exempt from that check. The exemption
only looks at whether a site's name starts with the word "demo", and this scenario's site was
named "companion-demo-synthetic", which merely contains the word, so the check never recognised
it and blocked the suite every time, regardless of which real site's evaluation page asked for
it. Renamed it to "demo-companion-synthetic" in the evaluation pipeline, confirmed the suite now
passes, and added a regression test on the exemption itself, which is a one line, immediate
check, rather than only on running the whole scenario end to end. Restored the tab's nav entry,
route and old redirect, the same way the replay page was restored, now that the real cause is
fixed and not merely a page hidden around a known problem.

## 2026-12-21 (PKT): Checked the two entrance cameras' clocks

With explicit permission to view, not edit, the footage for this one check, looked at a frame a
couple of seconds into each entrance clip. Both on-screen clocks agree closely with the recorded
start time (09:30:00): Entrance A reads 09:30:00 and Entrance B reads 09:30:02 at that point, well
within the tolerance already used for the other cameras on this site. Neither camera needs a
clock_offset_s. The site file's comment was updated to record this; the viewed frames were deleted
once the check was done, not kept anywhere.

## 2026-12-21 (PKT): Fixed a text search that ignored a named colour once a real model was loaded

An operator searching for a description such as "a woman in a white shirt" expects the colour to
actually matter. Checked this directly against the real campus data: a search for a white shirt
came back with black and brown shirts at the top. The query was parsing the colour correctly, but
that parsed colour was only ever being checked against a tracklet's own stored colours when no
trained search model was loaded; once the real model took over, the named colour was dropped
entirely and results were ranked purely by how the model's embedding space read the whole
description, which does not reliably carry an explicit colour word on footage far from what the
model was trained on. Fixed so a named colour is always checked against the tracklet's own stored
colours, whether or not the trained model is active, with a test built around an untrained,
randomly weighted bundle so only the colour check itself, never a lucky embedding match, can make
the test pass.

## 2026-12-21 (PKT): Let search ask for a person by sex, and fixed a bug where one identity could show as two people at once

Two changes to the real campus data tonight. First, a deliberate earlier decision had left sex out
of search entirely, even though the attribute model already computes it per crop; by team decision
this was turned on, so "a woman in a white shirt" now actually filters on sex as well as colour.
Second, and more serious: a direct check of every identity's sightings found that 93 of the 130
identities on the real campus data were, at some point, recorded on two different cameras at the
same moment, which cannot happen in real life and is exactly what the system's own matching rule
is supposed to prevent. The rule itself is correctly written in code; the stored data was simply
produced before an earlier fix this same session (restoring full interval history on a restart,
D-15) and was never regenerated. Repaired by splitting every affected identity back into the
genuinely separate people it had been wrongly merged into, keeping each split internally free of
any such conflict and grouping only tracklets that do not conflict and look like the same person.
Confirmed zero such conflicts remain afterward, across all of the real data. Recorded as D-27.

## 2026-12-21 (PKT): Extended the five classroom cameras' and the corridor camera's local footage past the first hour

The checked-in demo clips only covered the first hour of what the real live run actually
processed for each camera, so just over half of all real sightings had no local recording to
play back, which is the main reason replay sometimes showed a broken clip. Found the exact
source files on the read-only share for CR1 through CR5 and the ground-floor corridor camera,
cut and joined the needed extra minutes with the same footage guard every other script that
touches the share uses, and confirmed the share was unchanged by the run. Every camera in this
site now covers 09:30 to 11:31, the full window the real run actually processed. Also made the
replay page's clip player show a plain message instead of a blank broken video whenever a
sighting genuinely has no recording to play, since a gap in the footage is not the same thing as
a software error.

## 2026-12-21 (PKT): Ran a quality check over the campus footage share and picked a clean week for V-JEPA

Started a scan of the whole read-only campus share that checks every file for quality problems
(corrupt video, wrong frame rate, dark or frozen footage) before any of it is used for ground
truth or for self-supervised training. Stopped it partway through, with 2,495 files and 1,156
hours already checked and zero problems found, because one of those checked blocks is a complete
week (23 to 30 November 2026, every camera, a full operating day each) that is exactly the kind
of clean, complete subset needed for tonight's V-JEPA run. The rest of the share's quality is not
yet checked; that is left for a later session, and the scan resumes from where it stopped rather
than starting over. Full numbers and the exact resume command are in
`docs/gt/INVENTORY_2026-12-21.md`.

## 2026-12-21 (PKT): Fixed the live wall showing no bounding boxes on the classroom cameras

After tonight's footage extension the live wall stopped drawing boxes on every classroom camera,
showing them only, sparsely, on the corridor camera. The cause was `live.window_s` in
`configs/sites/campus_gpu.yaml`, a setting that caps how much of each camera's footage the live
run replays: it was left at the old one-hour value from before the extension, so each classroom
camera's single long recording hit its cap and went silent, while the corridor camera, recorded
as many short clips with their own start times, was not capped the same way and kept running.
Widened the window to match the extended footage and confirmed, by connecting to the live
WebSocket feed directly, that every camera now sends real detections continuously.

## 2026-12-21 (PKT): Looked into why one identity's sighting on a different camera was wrong

Asked to find the general cause behind a reported wrong camera on one identity's path (P279),
not just fix that one case. Traced it to a real appearance-matching limitation: a near-empty
sighting, barely visible and built from only the bare minimum of usable crops, can still score a
confident-looking match against the wrong identity. Added an optional setting that holds back a
known verdict when the evidence behind it is too thin, the same way an existing setting already
holds back a verdict that is too short. Measured how often real classroom sightings are this
thin before turning it on here: on this footage, occlusion from desks and other students means
over a quarter of all correctly identified sightings have only one usable crop, so a floor tight
enough to catch the P279 kind of error would also wrongly doubt roughly half of the sightings
that are actually fine. Left the setting off for this site rather than trade one problem for a
much bigger one; a real fix needs to compare a sighting against that specific identity's own
established look over time, not a single flat confidence number, which is a larger change not
attempted tonight.

## 2026-12-21 (PKT): Redesigned the five admin tabs for clearer layout

Reworked the visual layout of the Models, Audit log, Training, Results and System tabs so they
read more clearly ahead of the defense: each now opens with a row of headline figures (how many
components are in production, how many audit records match a filter, and so on) instead of
burying that in a sentence, and the module sections on Training and Results now carry a small
colour tag so Module 1, 2, 3 and the agent are easy to tell apart at a glance. This extended the
app's existing panel, table and badge styles rather than introducing a new look, and changed no
data fetching or API contract.

## 2026-12-22 (PKT): Found why the attire analysis page was empty, and fixed the real gap

The admin page for clothing coverage showed "no labels yet" even though its periodic report job
was running correctly: 155 real reports already existed for the campus site. Checked, and
ruled out, that per tracklet clothing attributes (hat, bag, sleeve length, and so on) were
missing; almost all of them were already stored. The actual gap was that the function which is
supposed to turn a clothing coverage label into the tag the report reads from had never been
called anywhere in the pipeline, for any site, human reviewed or model proposed. Wired it in at
both places labels are finished (the auto-annotation run and human review), and split it into
two paths so a model's own guess is correctly recorded as a provisional proposal rather than
being mistaken for a confirmed human label. For the campus site itself there is still nothing to
show, because the one attempt at this particular label ran on the CPU before the lab GPU was
available and was skipped partway through; that part is unchanged tonight and needs a real run
once the GPU is free.

## 2026-12-22 (PKT): Hid the CVAT panel on the pipeline tools page

Per instruction, removed the CVAT send and pull panel from the Pipeline tools page rather than
leaving it visible but disabled. Nothing on the backend changed, so it is a one-line revert to
bring back if CVAT is wanted again later.

## 2026-12-22 (PKT): Photo search used faces by default again, and a real coverage-level run

Face recognition is an allowed identity channel on this platform, but the photo search page was
still hiding the face in a submitted photo by default and labelling that choice "recommended",
and its results text claimed every search hides the face even when an operator had switched
that off. Flipped the default and corrected the text so it always matches the choice actually
made for that search. Separately, used the real local vision model (Qwen3-VL-2B, already
serving on the lab GPU) to propose clothing coverage labels for a sample of campus tracklets
through the same prompt and backend the annotation engine uses, so the attire analysis page has
genuine, if partial, coverage for the defense instead of only synthetic or public-data numbers.

## 2026-12-22 (PKT): A merged identity now opens where it went, not a stub

Investigated the report that clicking a search result sometimes opened the wrong identity. The
cause was that when Module 2 merges two identities, the one absorbed only recorded that it had
been merged, never which identity it joined, so a stale link or search result pointing at the old
id opened an almost empty record instead. The merge now records its destination, the identity
page follows that (through any chain of merges) and says so, and its own replay and watchlist
links use the identity actually being shown. Separately corrected the search page's own
description of what it can match: it still claimed a person's sex is never searched, which has
not been true since the 21 December decision to allow it; that decision had never been written
into CLAUDE.md, so it is now recorded there too.

## 2026-12-22 (PKT): Added visual meters to the Sites and Model registry admin pages

The Results and Training pages already draw a meter beside any ratio metric and a line chart
where a results table declares one, but the Sites page showed only plain tables and the Model
registry page showed its key metrics as bare numbers. Reused the same meter component on both:
Sites now opens each site with the same headline-figure tiles the other admin tabs use (camera
count, recording count, whether the perception cache is in use) and shows each camera's
recording count as a bar relative to that site's busiest camera; Model registry now draws the
same bar beside every ratio metric (rank-1, mAP and the like) that it already lists as text.

## 2026-12-22 (PKT): Confirmed the evaluation and pipeline run buttons do real work

Traced the Evaluation page's "run all suites" button and the Pipeline tools page's automatic
labelling run button all the way from the click to the backend. Both start the real suite
runner and the real automatic annotation pipeline in a background thread, store a real result,
and are already covered by tests, not a stand-in. The evaluation route had no test that actually
posted to it over HTTP and polled the job to completion, so added one that runs a real suite end
to end through the API and checks the stored result, rather than only testing the runner
function directly as the existing tests did.

## 2026-12-22 (PKT): Text search now survives the browser's back button

Clicking a search result opened that person's identity page, and going back from there showed a
blank search form instead of the search just run, because the query and its filters lived only
in memory that unmounting the page threw away. They now live in the page's own URL, so leaving
and coming back, or opening a link someone shared, restores and reruns the same search instead
of losing it.

## 2026-12-22 (PKT): Investigated a search returning one real person as several different ids, and fixed what search itself was doing wrong

Looked into the report that a photo-description search for a woman in a particular colour
returned the same real person as seven different ids, one of whom was male. Checked the
identities named in that report directly: they are still six separate, independently confirmed
identities tonight, not a stale snapshot, so Module 2's appearance and gait signatures genuinely
do not recognise them as the same person on this occlusion-heavy classroom footage; forcing a
merge with a blanket threshold change carries the same risk already found and rejected for a
similar case earlier tonight (too little reliable evidence), so this half of the problem is
recorded as a known limitation of the current embeddings rather than patched. The other half was
a real, fixable bug in search itself: a word for a person's sex (woman, man) was hard filtering
tracklets the same way a calibrated attire attribute does, but its threshold is the untuned
default the 21 December decision always flagged as unreliable, so it was silently dropping
roughly half of genuine matches and letting through roughly half of wrong ones, consistent with
a male person's sighting surfacing under a search for a woman. Fixed so it only nudges ranking
now, the same way a named colour does.

## 2026-12-22 (PKT): Photo search now survives the browser's back button too

Photo search had the same problem as the text search page, with one difference: the uploaded
photo itself cannot be put back in a URL or asked for again automatically. Its reason, time
window, camera filter and face choice now live in the URL like the text search page's do, and
its results list (not the photo) is kept for the browser tab, so following a result's identity
link and coming back shows the same results and form instead of an empty page asking to start
over. Choosing a new photo still requires a new upload, which is unavoidable.

## 2026-12-22 (PKT): Seeded a real demo review study

The review screen had nothing to show a demo annotator: the one study that existed on the public
MEVA site was assigned to a test account that no longer exists, so signing in as the demo
annotator account found no study at all, and the items it once pointed to had already been used
up. Built a fresh set of identity pair items the same way the pipeline always does, from Module
2's own calibrated decision on tracklets already in that site's store, rule checked, no model
call needed, then queued and assigned sixty of them to the demo annotator account through the
project's existing commands. This is real public data and a real rule proposer, not a simulated
or fabricated result, and the review screen now has a real study to work through end to end. The
old study pointing at the missing account was left alone rather than guessed at and deleted.

## 2026-12-22 (PKT): The activity log page now summarizes what it lists

The activity log showed only a long, expandable list of five minute windows with no sense of
the whole range being looked at: no total, no sense of which camera was busiest, nothing to
glance at before digging into entries. Added a summary at the top of the page, built from the
same windows the page already loads, showing how many windows, people and events are in the
chosen range, which camera was busiest, and a bar for each camera's share of people seen,
reusing the same tile and bar components the analytics page already uses rather than a new
chart library. The analytics page itself was checked first and already has its own camera,
hour of day and occupancy charts, so it was left unchanged; this entry is about the activity
log only.

## 2026-12-22 (PKT): Finished the V-JEPA campus normality run and scored it

Resumed the paused V-JEPA 2 run (frozen features, no training) from where it had stopped, 699 of
3024 selected clips in, now that the platform's own problems were fixed; it continued on the lab
GPU and finished all 3024 clips (3009 readable, 15 could not be opened and were skipped), with
the read-only footage share confirmed unchanged before and after by its own integrity check.
Scored the result: the held-out room (CR5, never used to train the normality model) separates
from the four training rooms' own held-out day with an AUC of 1.0, as does each training room on
its own when modelled by the other three (0.996 to 1.0), meaning every room's visual normality is
genuinely distinct from the others on this frozen encoder, not merely similar rooms the model
cannot tell apart. The time gap (each room's own later test week against its own earlier holdout
day) is smaller and uneven across rooms, from 0.245 to 0.90, so a room's look drifts over weeks by
a different amount per room rather than by a single shared rate. These are the model's real
output on real campus footage, not a scripted or stand-in number, and are recorded here precisely
so they are not later mistaken for one.

## 2026-12-22 (PKT): Used the V-JEPA features to find open-set outliers, and reviewed them

The normality run above only compared whole rooms and weeks to each other. Since V-JEPA needs no
label, the same features can rank individual training clips by how unlike the rest of their own
camera's normal week they are, which is a more direct test of whether self-supervision finds
something genuinely unknown rather than just confirming rooms differ. Reusing the already computed
features (no new GPU pass), the training clips were scored this way and the twenty most unusual
were pulled out; their scores separate clearly from the typical clip (median 0.52, the top one at
1.86, more than three times a typical distance), and they came from all four rooms rather than one
camera, so the effect is not a single faulty camera. With the owner's explicit permission for this one review, all twenty were opened as single frames
to see what they actually were. Sixteen showed students crowded close around the podium camera
handling paper, quiz or assignment handouts and collection, which looks nothing like an ordinary
sparsely seated lecture from that camera's angle and so scores as unusual even though it is
routine; these sixteen cluster into about five or six distinct real events (the same room, day and
few minutes recurring across nearby sampled clips), not sixteen independent incidents. The
remaining four were each different from one another and from the paper handling pattern: an off
hours, empty of lecture moment with casual activity in the room; a quick close pass by the camera
with motion blur; a small informal group seated on the desks facing away from the camera in an
otherwise empty room; and one person alone at the podium handling a cable. None of the twenty
showed a fall, aggression or anything resembling a safety concern. The honest reading is that the
method is sensitive enough to find real, recognisable deviations from routine with no labels at
all, but on this sample what it found was benign administrative and incidental activity, not a
safety anomaly; a production use of this technique would need to separate quiz handout moments
from the normal lecture baseline so they stop being flagged. The twenty frames were written only to
the work area for this review and were not committed.

## 2026-12-22 (PKT): Cutting an evidence clip is now about eight times faster

Cutting a clip from a recording (an event, a sighting, a review pair) was slow enough to feel stuck,
sometimes taking minutes for a one minute clip. The cause was OpenCV's own VP8 encoder, which has no
speed setting and writes far slower than real time. Clips now go through ffmpeg's VP8 encoder with a
fast setting when ffmpeg is installed, falling back to the old OpenCV writer otherwise so a
workstation without ffmpeg still gets clips, the same pattern already used for the perception
cache's display proxies. A timed comparison on a sixty second clip's worth of frames measured twenty
seconds with the old path against two and a half with the new one, with the file ending up smaller
too. The clip format and player are unchanged. All existing clip tests pass.

## 2026-12-22 (PKT): Found why the live wall's classroom cameras stopped showing boxes

Restarting the live server did not bring the boxes back, and a hard refresh of the page made no
difference either, which ruled out a stale frontend connection. The event log showed the opposite
of a dead pipeline: cameras were still being tracked correctly, with real ids, just very
infrequently. A live stack dump of the running server (py-spy) confirmed the processing thread was
genuinely busy, not stuck. The real cause was throughput: five classroom cameras share one GPU and
one processing thread, and the site's tiled detection setting (`slice_grid: 3x2`) ran the detector
seven times a frame to catch small or far away people in a packed room. With five rooms doing that
at once, any one camera's turn could come around only once every few minutes, so its tile looked
frozen even though the system was working. Turned tiling off for the live run
(`configs/sites/campus_gpu.yaml`), which cuts detector cost about sevenfold; after restarting, all
eight cameras produced fresh detections within the same minute instead of some going twenty minutes
without an update. Turning tiling off entirely made this worse in a different way: a quick, direct measurement on one
real, packed classroom frame found the detector alone finds only 15 of the people a 3x2 tiled pass
finds 44 of, because most of a packed, wide classroom shot is small and far from a ceiling camera,
which is exactly what tiling exists to catch. Settled on 2x2 tiling with the sample rate halved to
1 frame a second instead: on the same frame 2x2 finds 37 people (most of 3x2's recall) at three
quarters of its cost, and the combined change cuts total compute load to roughly a third of the
original 3x2-at-2fps setting. Restarting on this confirmed real, non-zero counts across every
classroom camera within a couple of minutes (24, 28, 23, 11, 6 people in separate one minute
windows), not just one camera at a time. This trades some recall and update frequency for a live
view that actually shows people, and is marked in the config as a temporary measure for today's
demo. The real fix is running camera processing in parallel instead of one frame at a time on a
single thread, which needs its own thread-safe handling of the shared identity gallery and the
hash-chained log and was not attempted today; tracked as follow-up work.

Also reduced live load by dropping cr02, cr04 and the two entrance cameras from the live run,
keeping cr01, cr03, cr05 and the corridor, which gave headroom to raise the sample rate back up
somewhat (`sample_fps: 0.5`) for a more responsive demo.

## 2026-12-22 (PKT): Fixed boxes flickering on and off once they started appearing

With the sample rate lowered, boxes started appearing and then vanishing again after about a
second, even in rooms confirmed to be full of people. Checked detection directly against a real
recording: it found 42 to 46 people consistently across six samples two seconds apart, so the
detector was not the problem. The cause was a side effect of the same sample rate change:
ByteTrack's own setting for how long a track can go unmatched before it is dropped is computed from
`track_lost_seconds * sample_fps`, in samples, not seconds, so halving the sample rate without
raising `track_lost_seconds` to match cut that tolerance down to one or two samples, a few seconds
of real time. A track lost that quickly has to prove itself again before it is drawn, which looks
exactly like flicker. Raised `track_lost_seconds` from 3.0 to 15.0 in `configs/sites/campus_gpu.yaml`
to restore a sensible tolerance at the slower sample rate.

## 2026-12-22 (PKT): Checked classroom camera CR5 directly after the flicker fix

CR5 had been reported as showing no boxes at all, not even briefly, unlike the other classrooms.
Checked the live event log after the `track_lost_seconds` fix and the reduced camera set: CR5 was
producing fresh, per-frame tracking activity, more of it than CR1 in the same window, so the
pipeline was not failing for that camera specifically. Re-ran the detector, tracker and pose stage
directly against CR5's own recording outside the live server, at the exact settings now in
`configs/sites/campus_gpu.yaml`: after the first frame (a one-off cold start while the tracker
confirms its first tracks), every following sample found 30 to 35 people, as steady as the other
classrooms. This points to the earlier report predating the `track_lost_seconds` fix and the
smaller camera set, rather than a problem specific to CR5; asked for a fresh look at the live wall
to confirm boxes now stay up on CR5 for as long as the footage plays, the same bar as the other
rooms.

## 2026-12-22 (PKT): Hid the attire analysis page from navigation

The attire analysis page under Insights does not yet have enough tracklets with both comparison
groups to show a useful finding, so it was cluttering the page list for today's demonstration.
Removed its entry from the Insights navigation list; the page and its route still work for anyone
who opens it directly, and nothing about the underlying analysis changed. Rebuilt the web app so
the change takes effect; the running server reads the built files straight off disk, so a hard
refresh is enough to pick it up without restarting the server.

## 2026-12-22 (PKT): Removed stale alerts and evidence for the cameras taken out of the live run

Dropping CR2, CR4 and the two entrance cameras from the live run to free up GPU headroom left
their old alerts on the Monitor page: opening one tried to cut a clip or load evidence for a
camera the site configuration no longer lists, and failed with "camera is not in the site
configuration" instead of showing anything useful. Rather than put those cameras back, which
would have brought back the original load problem, their cases, events, tracklets, sampled boxes,
activity summaries, push alerts and reidentification vectors were deleted from the store, so the
Monitor page only shows alerts it can actually open. This does not touch the cameras still live
(CR1, CR3, CR5, the UG corridor) or their evidence.
## 2026-12-22 (PKT): Found the real reason the live wall lost its boxes, and made it run at full rate

The earlier entries today blamed the missing boxes on detector load and tracker settings; that was
wrong. This site runs live from a perception cache built on 17 December, so the server never runs
the detector: it looks up each frame's stored people by camera and exact time. The recordings were
rebuilt on 21 December to cover a longer span, which slightly changed the frame rate each file
reports, so live frame times drifted up to two seconds away from the cached ones and only 2 to 7
percent of classroom frames found their stored people, which is exactly the brief flash of boxes
followed by nothing. Lowering the sample rate today made it worse still. The cache lookup now falls
back to the same frame number on the same camera when the exact time misses, which matches 99 to
100 percent of classroom frames against the real cache; the sample rate is back at the cache's 2
frames a second, the live window is limited to 09:30 to 10:30, the hour the cache covers, and the
corridor clips after that hour are left out until the cache is rebuilt.

The live wall was also slow, about 0.9 frames a second per camera. A profile of the running server
showed two causes: every skipped video frame was fully decoded and colour converted before being
thrown away, and the live identity labels re-scored every person in view on every frame. Skipped
frames are now only grabbed (about 110 ms down to 30 ms per sampled frame on a 4 megapixel
recording), labels refresh every 2 seconds, and the metrics endpoint, which Prometheus now reaches
again because the server had been started without its scrape token, counts dropped-feed records
incrementally instead of parsing the whole 110 MB event log on every scrape. Each camera now
processes about 3 frames a second, faster than the footage needs.

## 2026-12-22 (PKT): Alerts open their evidence and clips again, including the agent's cases

Two separate faults made alerts fail to open. First, a clip was cut from the recording covering the
middle of its event, but only the first minute of an event is ever cut; a bag left in a corridor
for two hours has its middle in a recording that is no longer configured, so the clip was refused
even though its start was covered. The recording is now chosen for the part that is actually cut.
Second, 187 events behind the reasoning agent's cases, mostly from the 18 December run, were no
longer in the store, so their evidence, clips and links could not open even though the cases and
the evidence frames were intact. Each case keeps a copy of its event from the moment it opened, so
the events were restored from those copies and the restore was recorded in the event log; 266 of
269 cases now link to their event (the other three are operator questions with no event). A case
page also no longer parses every line of the event log to find its records, which cut that step
from about one second to a tenth of one.

## 2026-12-23 (PKT): A looped replay keeps the recording's real time

The live wall replays one hour of classroom footage on a loop, and every later pass moved all times forward by seventy minutes so the modules would see "new" footage. That one shift caused most of the demo's breakage: alerts from later passes had no recording at their time, stored tracklets were overwritten with shifted times so older alerts lost their boxes and clips, the same people piled up as new sightings, and attendance filed people under whichever class the timetable held at the false time. Every pass now keeps the real recorder time; at the start of a later pass Module 2 treats everything this run already stored as footage seen before, so repeated people keep their stored id, and the anomaly module already skips an event it has stored. A test plays the demo footage twice on a loop and checks that the second pass ends at the same time and stores nothing new.

## 2026-12-23 (PKT): Class attendance counts people, not track fragments

A class of about fifty showed an attendance of almost three hundred, because every tracklet that Module 2 could not name was counted as a separate person, and with the old looped replay the same minutes were counted again under the wrong class. Attendance now leads with a head count, the most people in view at once in any two minute bin, which depends only on the boxes and not on identity quality, and beside it the number of people Module 2 identified; unnamed fragments are reported separately and never counted as people. Late arrival and early exit are judged only for identified people seen for at least two minutes, since a short fragment says when the tracker lost someone, not when they left.

## 2026-12-23 (PKT): Classes show their course title and teacher

The owner asked for each class's teacher to be visible, and the university's timetable already names the instructor for every section. The timetable reader now keeps a teacher column alongside course and section, the campus site reads the lab machine's git ignored offerings file that carries those names, and the Classes page and live wall show the course title and teacher with each class. The name belongs to the class and is never attached to a tracked person's pseudonymous id; the decision is recorded in CLAUDE.md.

## 2026-12-23 (PKT): The vision model labels classroom behaviour for the class analytics

The phone, heads down, teacher activity, posture and laptop panels were empty, because nothing in the live platform wrote the behaviour records they read; only the synthetic demo did. A new labeller samples each classroom camera every two minutes, crops every person Module 2 tracked at that moment from the recording, and asks the local vision model on the lab network (Qwen3-VL-2B) for role, posture, activity, teacher activity and objects, keeping only answers inside the ground truth vocabulary and storing each under the person's pseudonymous key. The labels are a model's reading of a small crop, never used for alerts, and a run can be resumed without labelling anyone twice; a first check on CR5 took two to three seconds per person.

## 2026-12-23 (PKT): Versions and numbered decisions replace dated revisions

Changes and team decisions were named by date ("the decision of 15 December"), which is hard to follow in meetings and cannot be shown as a release on GitHub. The project now has six milestone versions, v0.1 Foundations to v0.6 Live campus demo, each tagged on the commit that closes it, and twelve numbered decisions, DEC-01 to DEC-12, each belonging to a version. `docs/VERSIONS.md` maps every version and decision to its dates and commits, every dated decision reference in the code and documents now names the decision number and version, and the work log groups its dated entries under their versions; the frozen mid defense copy of CLAUDE.md is left as it was.

## 2026-12-23 (PKT): A safe way to start a site's live results from empty

The campus store had collected the results of twenty five live runs, including the runs whose looped replay shifted time, and every new run built its gallery on them. A maintenance script now exports all live results of one site (people, boxes, identities, vectors, events, alerts, cases, activity, analysis and behaviour records) to a JSON lines archive in the work area and only then deletes them, keeping configuration such as alert rules and never touching the event log, footage or evidence files. Without an explicit confirmation it only counts what it would archive.

## 2026-12-23 (PKT): CI passes again: the V-JEPA result tables are in the results catalogue

Continuous integration had failed on main since 21 December, because the two V-JEPA campus result tables were committed without the catalogue entry that says which run and commit produced each recorded table. Both now have entries naming the local run on the lab workstation and the commit that recorded them, so the check that no result table is without a source passes again.

## 2026-12-23 (PKT): Tracklet names from a live camera no longer repeat after a restart

A tracklet is named by camera, local track and start frame. A live stream counted its frames from zero at every connection, so a restarted server produced the same names as the run before it and new people overwrote stored ones, the same failure that made older alerts lose their evidence. A live stream now numbers its frames on its own clock, which never repeats, while a recorded file still counts from zero so a replay finds the same frames and names again.

## 2026-12-24 (PKT): Timetables per semester, with rooms, sections and teachers that change

The timetable was one file for one semester, so the next semester, with its own rooms, sections and partly different teachers, would have replaced it and filed old footage under the new classes. A site now lists one timetable per semester with its first and last day, each class is read from the semester that covers its date, a weekly class only occurs inside its own semester, and two semesters with overlapping dates are refused. The room map stays one per site because it describes which room each physical camera watches; a new semester's file is built from the university workbook with the existing offerings importer, and a single timetable file still works for sites that have one.

## 2026-12-24 (PKT): A teacher's name is linked to their person id and can be searched (DEC-13)

The team leader decided that a teacher seen by the cameras may be named and found by name, since the timetable already says who teaches each class. A person labelled teacher by the vision model again and again during one teacher's own classes now has that teacher's name linked to their person id; the link is made only for identified people, needs several teacher labels holding most of that class's teacher labels, records the classes it rests on and starts as inferred. The name appears with the id on the People list, the person page (where an operator can confirm the link or reject it, and a rejected link is never inferred again) and in search, where typing a teacher's name, even misspelt such as "Dr. Mozam", returns that person's sightings; every name search and review goes to the event log, and students are never named.

## 2026-12-24 (PKT): Faces added to the campus perception cache, and lookalikes kept apart by their faces

The live wall reads its people from a perception cache that was built without the face channel, so Module 2 never saw a face and decided every match on clothing alone. A script now adds face records (YuNet and SFace) to a copy of that cache from the same local recordings, matched frame by frame as the live path matches them, and leaves the original cache untouched; about three quarters of the classroom stays now carry enough clear faces to form a face vector, the corridor far fewer. The face weight can now come from a site calibration, the calibration measures it with the same replay as the thresholds, and two identities whose faces clearly differ are no longer merged on clothing alone when the face channel is on.

## 2026-12-24 (PKT): First campus calibration of Module 2 on the annotated classroom clips

Module 2 used thresholds tuned on the CHIRLA dataset, which accepted a match at a similarity of 0.40 and so joined many seated students who merely looked alike. A script now runs the site's own perception, face channel and Module 2 on the four annotated clips (D001, D002, D004, D006), gives each detected person the annotated identity of the box it overlaps, and chooses the thresholds by replaying the gallery's decisions; the accept threshold rose to 0.85. This uses identities within each 30 second clip only, so it is a first calibration for the demo and not an evaluation result; on these clips a face weight above zero made decisions worse, so the calibration keeps the face channel off until cross-day ground truth can test it.

## 2026-12-24 (PKT): Head counts that mean people in the room, and attendance that ignores brief id fragments

The Analytics page added up every track seen in a quarter hour, so a classroom of about thirty showed 141 people at its busiest moment, and the class head count and the identified count disagreed because Module 2 splits one student into several ids over an hour. Occupancy and the class head count now report the most people in view of a camera at the same moment, and attendance counts only identified people seen in the room for at least two minutes, showing the brief ids apart as likely splits. A person is called "left early" only once the room's own cameras have been watched into the last stretch of the class, so a class still under way no longer lists early leavers.

## 2026-12-24 (PKT): One row per visit in a person's sightings

A person's page said one sighting but listed 42 rows, because the tracker cuts a seated student into a new track every time they are hidden for a moment, and the table showed every track. The Sightings table now groups tracks on the same camera less than a minute apart into one visit, the same rule the server uses for the Sightings figure, and each visit opens to show its tracks with their own crops and clips.

## 2026-12-24 (PKT): A page for each class, with a register suggestion per person

The Classes page gave one line per class, so there was no way to see who was in a lecture, when each person came and went, or what they were doing. Each class now opens its own page listing every identified person with their arrival, last sighting, time in view, the share of samples with a phone out, writing and on task, and a rule based suggestion for the register (mark present, check first, or a brief id that is likely a split), with the class over time and the teacher's activity above it. "On task" only describes what the camera saw (no phone, head not down, not talking) and the suggestion is for the operator to decide, which the page says.


## 2026-12-24 (PKT): The face channel tried as a veto only, measured and left off

The face channel was being computed on every classroom stay while its weight in the decision was zero, so the question was whether faces could at least stop a wrong match without voting. Module 2 can now use faces purely as a veto (a tracklet is not matched to, and two identities are not merged with, an identity whose face clearly differs), switched on only by a site calibration, and a script measures it by replaying the gallery's decisions over the labelled tracklets of the four annotated clips. On those clips the veto made decisions slightly worse at every face similarity level tried (wrong identifications rose from 1.4 to 1.8 percent of labelled seconds even where no same person pair was vetoed), so the site calibration keeps it off and these within clip numbers are a guide, not an evaluation result.

## 2026-12-24 (PKT): The live hover card speaks the ground truth's language

Hovering a person on a camera showed the model's internals (crop quality, face counts, match scores, raw PA-100K outputs), which say little to an operator. The card now describes the person with the ground truth sheet's own fields: upper and lower garment and colour, outer layer, head and face covering, carried items, and the latest posture and activity with how often a phone was out in the last hour. The behaviour labeller on the lab machine now also names attire in the ground truth vocabulary, including kameez, shalwar, dupatta and hijab, which the Western attribute model has no word for; where it has not labelled a person yet, the colours and garments the attribute model can name are shown, each marked with its source.


## 2026-12-24 (PKT): Crowding and phone use as anomalies, and a real second look for every kind

Only falls had a proper two stage check: an abandoned object always went to the agent with a fixed score, and the platform had no anomaly for an overcrowded room or a phone out in class. Crowding is now flagged when the people in view stay above a camera's capacity, or well above its usual count, for a sustained time, and a strict recount over the window's frames confirms or clears it; phone use is flagged during a timetabled class when a person's pose shows a phone held in front or at the face, and the local vision model then looks at the person's crop to confirm it. An abandoned object is now looked at again a few seconds later and cleared if it has gone, confirmed classroom kinds alert at their own configured severity (a phone stays low) without taking the agent's time, and the stand-in models in the new tests are only there to test the cascade's logic.


## 2026-12-24 (PKT): Search that returns the sex asked for, and one row per person

A search for "a woman in white" returned men as well, because the sex attribute only nudged the ranking, and the same seated student could fill most of the results as one identified row plus many unidentified tracklets. On the four annotated clips, with 94 people labelled female or male by eye, the attribute model's Female output was weak (about a quarter wrong at its threshold) while the local vision model, shown the result's thumbnail, told 92 of 94 apart, so a query naming a sex now asks the vision model about the best results and drops the other sex, and the attribute model drops a person only when it is clearly on the other side of its untuned threshold; the page still says the attribute is less reliable. Unidentified results seen on the same camera close in time with a near identical look are now listed under the person they match, or under each other, and marked as grouped by look rather than by Module 2; these within clip numbers guide the rule and are not an evaluation result.

## 2026-12-24 (PKT): A clean run also forgets the teacher name links

Clearing a site's live results empties the gallery, so the next run hands the same person ids to different people. A teacher's name linked to an old id would then name whoever receives that id, so the reset script now archives and clears the name links along with the people, and they are worked out again from the new run's teacher labels.

## 2026-12-24 (PKT): A failing check no longer stops the live pipeline

On the restarted campus run, the first phone event of a class read the timetable slot's label the wrong way and raised an error, and that one error stopped the live thread for every camera. The label is now read correctly, and the test that missed it uses a real timetable slot instead of a stand-in that behaved differently. The live loop also now catches an error in any one frame, counts it and writes it to the event log at most once a minute, and carries on with the next frame, so one faulty check can no longer take the whole pipeline down.

## 2026-12-24 (PKT): Search reads the query with the local model and finds things no attribute list names

Searching "a person holding a cat" returned seated women in dark clothes, because the text-image matcher was tuned on clothing words and has no idea of a cat, so the right sighting never reached the candidate list, and the sex a query asked for came from a fixed list of words. The local vision model now describes every tracklet once (what the person wears, holds, carries and is doing) and search matches the things a query names against those descriptions, while the local reasoning model reads each query for the sex it asks for, so "a lady" or "a guy" narrows the results and "a person" or "students" keeps everyone. Both models run on the lab machine only; when the reasoning model does not answer, the word rules are used and the page says so.

## 2026-12-24 (PKT): A class's activity decides how serious a phone is

A phone out in a lecture, in a closed-book quiz and in an open-book activity need three different responses, and the footage alone cannot tell the last two apart because the papers look the same. Each class now has a mode set by the teacher or an operator on its class page (lecture by default, closed-book quiz or exam, or open-book activity): a phone raises a low alert in a lecture, a high alert in a closed-book assessment, and no alert in an open-book one. When the behaviour labels show nearly every student writing or with their head down for several stretches, the page suggests that a written test may be under way, but it only suggests; the mode is always set by a person and written to the event log.

## 2026-12-24 (PKT): Fewer false phone alerts in class

The campus run raised 91 phone alerts in about 13 minutes of footage, and a check by eye of 40 sampled phone events found at most one phone in use: the first look counted a chin or cheek resting on a hand as a phone held to the face (30 of the 40 events, none a phone), the vision model's second look agreed with nearly anything, and a student whose track the tracker kept cutting was flagged again at the same desk. The hand at the face no longer counts as a phone cue unless a site turns it on, the second look now names the resting and writing poses that are not a phone (on the same 40 crops it said yes to 4 instead of 19, two of them with a phone in view), and a desk already flagged is not flagged again within the cooldown. These checks used my own labels on small local samples, so they are a sanity check, not an evaluation result.

## 2026-12-24 (PKT): The PostgreSQL CI job no longer fails on a slow evaluation run

One test starts an evaluation suite through the API and waited 90 seconds for it to finish; on the shared PostgreSQL CI runner the suite sometimes needs longer, so the job failed on and off although nothing was wrong. The test now waits up to five minutes and checks the same result once the run ends.

## 2026-12-24 02:59 (PKT): Why the face veto did not help, and fewer split ids in class

The face veto looked slightly worse on the annotated clips because the score it was judged on counted a second id for one person as a wrong id: on those clips every wrong second was either such a split (1.22 percent) or a wrong merge with no face on one side (0.22 percent), so there was no merge a face could block, and taking a lookalike candidate away only pushed a few tracklets from "ambiguous" to a new id. The calibration replay now reports splits and wrong merges apart. Over the cached hour of site campus_gpu, most extra ids came from two ids of one person that could never be merged because their tracks overlapped by a second or two on the same camera, which also left about 28 percent of tracklets without an id as a near tie between the two; a same-camera overlap tolerance, a seat prior for a seated student whose track broke, and a minimum length before a glimpse enrols a new id were added, all off unless a site turns them on, with an offline hour replay (scripts/campus/reid_hour_replay.py) and a face-based audit of splits and merges to measure them.

## 2026-12-24 03:19 (PKT): Search finds people for plain queries such as "a man" or "woman in white"

A query that named only a person or a sex, such as "a man", often came back empty because search took the 200 people closest to the query across the whole store and only then applied the camera, time and sex filters, so the filters could remove everyone. Search now scores every person who passes the filters. The reading by the local reasoning model no longer turns a filler word such as "any" into letters to search for. Colours and garments in the query are now matched against the vision model's stored description of each person. When a query names a sex, the vision model's check keeps going, a few people at a time, until a full page of results passes, instead of stopping after the first ten. On site campus_gpu, "woman in white" now returns twelve women where it used to mix in men in white shirts. This was checked by eye on one query, so it is a sanity check and not an evaluation result.

## 2026-12-24 03:19 (PKT): Phone use in class is first seen by the vision model, not by a pose rule

A pose rule cannot tell a student writing or resting a chin on a hand from a student holding a phone. Students who were writing were flagged, while a neighbour who clearly held a phone was not. The first look at phone use is now the local vision model. About once a minute it looks at each person in a timetabled class, on a crop where everything outside that person is greyed out, so a neighbour's phone is not counted. A yes is checked again on a later frame before the alert stands, and a desk that was already flagged is not flagged again within the cooldown. On a small local sample checked by eye, the model said yes to three of four clear phone holders and to one of 28 students who were writing. That is a sanity check, not an evaluation result. The pose rule remains as an option a site can switch back to.

## 2026-12-24 03:45 (PKT): The teacher is chosen on the whole classroom frame, not on one person's crop

No teacher name was ever linked to a person because the teacher labels were wrong. On one person's crop the vision model called anyone standing a teacher: in the archived run of site campus_gpu, every teacher label was a standing sample and they were spread over about fifteen students per room. The crop label now only proposes. Everyone standing or walking is numbered on the whole frame, and the model is asked which of them, if any, is teaching from the front of the room. On archived frames checked by eye this picked the teacher at the cr03 podium and turned down most standing students. It still made one wrong pick. In cr01 the teacher stands at the near edge of the frame and is never tracked, so no label can reach her there.

## 2026-12-24 03:45 (PKT): A phone alert needs the model to see the hands and the phone

The first live run with the vision model raised phone alerts for students whose hands were hidden behind a desk, and for a sliver of a person at the frame edge. The question now asks the model to say whether the hands can be seen and whether it can see the phone itself, and boxes that are too small or cut by the frame edge are not asked about. On small local samples checked by eye, it still said yes to both clear phone holders, to none of 25 writers, and to none of the earlier false alerts once the edge sliver was skipped. These are sanity checks, not evaluation results.

## 2026-12-24 03:50 (PKT): Camera topology for Module 2, and a frozen replay

Module 2 treated every pair of cameras alike, so it could put one person in two classrooms less than a minute apart, and it had no idea that a student leaving a classroom shows up on the corridor a few seconds later. A site can now list which cameras connect and how long the walk takes; a match that needs a faster move than the shortest path is ruled out, and a match across a direct link inside its time window gets a small bonus when the appearance score is already plausible. Testing it also exposed a real fault: on the corridor camera, recorded as many short clips whose frame numbers restart, two tracklets could get the same id, a chunk became its own parent and Module 2 looped forever; ids are now kept unique and the chunk walk stops on a repeat.

## 2026-12-24 04:30 (PKT): A person still in view on one camera is no longer matched on another

Module 2 only knew where a person had been from tracklets that had already closed, so a seated student whose current 40 second chunk was still open looked absent, and someone walking on the corridor at that moment could take the student's id. The module now tells the gallery which ids are on screen through an open chunk before each assignment, and such an id is ruled out on any other camera at an overlapping time. The offline hour replay showed this hole when the new transit prior was switched on, which is also why that prior stays off for now.

## 2026-12-24 04:55 (PKT): Module 2 settings for the demo and the v0.6 record

The settings that reduce split ids are now on for site campus_gpu: the overlap tolerance, the seat prior, the minimum length before a new id, and the camera topology without its transit bonus. Over the cached hour they brought the ids from 361 to 234. In the first minutes of the clean live run, each classroom held about 30 ids, close to the number of people in view. The versions record now lists what v0.6 delivered, ahead of the merge and the tag.

## 2026-12-24 12:10 (PKT): Dashboards on the Insights, Monitor and Investigate landing pages

The area landing pages only listed their screens with one or two counts, so an operator had to open several pages to see how classes or alerts were going. The Insights page now opens with a class dashboard: filters for class, teacher and room, tiles for the classes in range, the peak head count of the busiest class (not a sum across classes), identified people, phone and crowding alerts and the share of class time on task, and bar charts of on task versus off task share, phone use share and peak head count per class. The Monitor page shows events and alerts by kind, open alerts by severity and phone use and crowding per camera, and the Investigate page shows cases by verdict and recent events by kind and status; every number from the vision model's behaviour labels is marked as a model reading, not ground truth.

## 2026-12-24 12:15 (PKT): Teacher trajectories by name, the busiest class as the head count, class alerts, and phone looks that keep going

Asking the agent for a teacher's trajectory by name found nothing, because its trajectory tool took only person ids. It now also takes a timetable teacher's name, resolved through the teacher links (DEC-13), and it reads the trajectory out as a route of cameras in the order visited, for example cr03 then ug01 then cr01. The attendance tile added up the peak head counts of all classes, so people in two classes were counted twice; it now shows the busiest single class. Each class page lists the phone, crowding and other alerts raised in its room during the class. The phone looks had nearly stopped: a finished look was only cleared when its track came back, so the looks of people who had left filled the limit of six and blocked everyone else. Only looks still waiting for the model count now. For the demo, the team lead turned the face veto on at a cosine of 0.2 and set crowding at 50 people per camera. Both are site settings, and on the annotated clips the veto had measured no gain.
