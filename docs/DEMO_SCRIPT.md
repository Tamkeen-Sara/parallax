# Demo script: every screen, in order, with what to say

Run time about 25 minutes. Keep the deck open for the talking slides and switch to the app for each part below.

## Before the meeting (30 minutes ahead)
1. Start the server so the live screens have data:
   `parallax serve --site configs/sites/campus.yaml --speed 2`
   This resets the store and replays the CHIRLA and Avenue footage. Wait about 10 minutes so Live, People and Activity fill.
2. Build review items for the annotator demo (the store was just reset):
   ```
   P="python -m parallax.cli.main"; S="--site configs/sites/campus.yaml"; W=runs/annotation/campus_live
   $P annotate records --from-store pairs --max-pairs 300 --out $W $S
   $P annotate run --task identity_pair --records $W/records.jsonl $S
   $P annotate gold --task identity_pair --gold $W/gold.json --fraction 0.1 $S
   ```
3. Check you can sign in as an admin, an operator and an annotator account. Passwords are set with the PARALLAX_NEW_PASSWORD environment variable and are never written in the repo. Use three browser profiles or windows so you do not sign in and out during the demo.
4. If the live replay is not ready in time, start with `--no-reset --no-live` instead and skip the Live screen. Keep the screenshots in `docs/` or your phone as a fallback.

## Part 1. Operator: the live desk (5 minutes)
1. Home page: signed in or out, the logo returns here. Say: the public page explains the product, the console is behind sign in.
2. Live: camera wall and alert queue. Point at the status lights (pipeline running, live feed). Say: Tier 1 runs on every frame, uncertain cases go to the agent.
3. Cases: open one. Say: every sentence cites evidence and can be replayed from the log.
4. People, then one identity: open the trajectory. Explain a pill: several tracklets in a row on one camera are one stay that the tracker cut into pieces, not movement. A line between pills means seen next. Cameras overlap here, so "at the same moment" is normal.
5. Search, text first: type a clothing description. Then Search by photo: choose a crop saved from People, give a reason of at least 15 characters, set a time window, leave Hide faces ticked, run it. Say: masking keeps the search about clothing and build, costs about 8 points of rank-1 in our test, and the choice and the reason are written to the audit log. Untick it to show the switch.
6. Activity: summaries per camera and window, each entry linked to a frame.

## Part 2. Annotator: Review (6 minutes)
1. Sign in as the annotator. My work: the study, progress, Start button.
2. Review: explain the screen. Two clips play side by side. The orange box is the person this tracklet is about, grey boxes are other people, and no identity is drawn, so the blind condition stays blind. When the proposal is shown, the system label appears under each clip.
3. Keys: Up and Down choose, Enter confirms and opens the next item, Left and Right step, Space plays, Tab moves between buttons. The mouse works the same. Pick "Not sure" once to show escalation.
4. Do three items. Say: every key press is timed, pauses over a minute are not counted, and Undo last reverses the previous decision.

## Part 3. Adjudicator (2 minutes)
Sign in as the adjudicator. Adjudicate: the "Not sure" item appears with the reason. Pick a final label and save. Say: this is also where two annotators' disagreements are settled.

## Part 4. Admin (8 minutes)
1. Overview and Users: approve a sign up and set roles. Say: sign up creates a pending account with no role.
2. Annotation: Create a study. Pick the task, annotators, queue size and the share given to a second annotator. Then show the dashboard: progress, agreement (kappa), results by condition A, B and C, per annotator, and the export. Say: conditions measure whether showing the machine's guess makes people lazy.
3. Pipeline tools: the automatic labelling run (do not start a long one), CVAT (it will say it is not reachable until CVAT is started), and the companion prior (status, edges, switch). Say: the switch lasts until a restart and needs the supervisor's agreement for campus data.
4. Models: the registry, licence tags and the promotion gate. Say: the clean appearance bundle is promoted for campus use (forced past the gate, Celeb-reID missing). The contaminated one stays staged and unused.
5. Evaluation and Training results: open one report.
6. Attire analysis: the concealing garment trend page. Say: this group is an evaluation stratum only and no decision code reads it; tests enforce that.
7. System health: event log integrity, throughput, latency.

## Part 5. Campus slice (3 minutes, if it ran)
The slice runs with RF-DETR, RTMPose and the clean appearance model, and with the vision-language steps only if the local Qwen3-VL container is up. Open the manifest of the run and the labelled clip. Show the counts per label type, the skipped steps with their reasons, and which models were stand-ins. Say: this slice finds problems, it is not an accuracy result, because there are no campus labels yet.

## If something breaks
Say what it is, switch to the screenshots, and move on. Do not fix live. Note it and add it to the list of things the slice taught us.
