# Ground truth sprint: build spec for Claude Code

Version 1, 4 December 2026. Source of every decision: the docs "Parallax Ground Truth: Frozen Plan v1" and "Parallax Ground Truth: Concepts and Rationale". Do not change a decision here; if something is impossible, stop and report.

## Hard rules (apply to every task)

1. **The footage is the only copy and is read only.** Never write, rename, move, transcode in place or delete anything under the footage root. Open files read only. Every script must refuse an output path inside the footage root (resolve both paths and check). Pass the footage root as a command line argument or `PARALLAX_FOOTAGE`; never hardcode it.
2. **No model output in ground truth.** No task may import detections, tracks, poses or proposals into the CVAT ground truth project. Models may be used only to choose clips (targeted stratum), never to label.
3. **Reproducible.** Every random choice takes `--seed` (default 20261204) and writes the seed into its output.
4. **Outputs** go under `runs/gt/` unless stated. Each script prints what it wrote.
5. **Pseudonymous.** No real names in any output except the offering table's teacher column.
6. Text style in any document you write: no em dashes, no en dashes, no emojis.

Priority order (labelling starts Friday afternoon): T1 and T2 by 13:00, T3 to T6 by 18:00, T7 and T8 by Saturday morning. Anything not tested by then falls back to the sheet version.

## T1. CVAT label configuration v0.2 (needed for calibration)

Output: `configs/annotation/cvat/gt_v0_2.json`, in the same format as the existing `person_track.json` (a list of labels; each attribute has `name`, `mutable`, `input_type`, `default_value`, `values`).

Labels:

- `person` (rectangle, used as a track; the CVAT track is the local ID)
  - `local_id` text, immutable (P1, P2, ... unique within the session)
  - `visibility` select, mutable: visible, partly_hidden, mostly_hidden
  - `posture` select, mutable: sitting, standing, walking, running
  - `activity` select, mutable: none, using_phone, using_laptop, writing, reading, hand_raised, talking, head_down
  - `teacher_activity` select, mutable: none, at_board, writing_on_board, presenting, explaining
  - `upper_garment_type` select, immutable: unset, shirt, t_shirt, kameez, kurta, jacket, sweater, coat, other, covered_by_outer, cannot_see
  - `lower_garment_type` select, immutable: unset, trousers, jeans, shalwar, skirt, shorts, other, covered_by_outer, cannot_see
  - `upper_colour`, `lower_colour` select, immutable: unset, black, white, grey, blue, red, green, yellow, orange, pink, purple, brown, beige, multicolour, other, cannot_see
  - `outer_layer` select, immutable: unset, none, jacket, coat, shawl, dupatta, chador, abaya, other
  - `head_covering` select, immutable: unset, none, cap, hijab, scarf, turban, other, cannot_see
  - `face_covering` select, immutable: unset, none, partial, full, cannot_see
  - `carried_item` select, immutable: unset, none, backpack, handbag, bag, laptop, other
  - `description` text, immutable (one sentence)
- `object` (rectangle): `object_class` select immutable: bag, backpack, laptop; `owner_local_id` text immutable (empty if unclear)
- `ignore` (rectangle): no attributes (people through doors or windows, reflections, people on slides or posters)
- `scene` (tag, one per clip on frame 0): `room_state` select: class_in_progress, break, empty, other_activity; `lighting` select: normal, low, backlit, mixed; `quality` select: none, blur, glare, heavy_compression, freeze
- `notable` (tag, placed on the first frame of the event): `end_seconds` number; `family` select: safety, movement, object, policy, other; `note` text

Not in this file: footwear, glasses, gender, role (gender and role live in the ID registry), keypoints (a separate audit project later).

Test: import into a CVAT project named `gt-blind`, create a task from any short video, draw one person track, set every attribute, export as "CVAT for video 1.1", and confirm every attribute appears in the XML.

## T2. CVAT hosting helper

Output: `docs/gt/CVAT_HOSTING.md` with exact commands for Windows and Linux: install Docker, clone CVAT, set `CVAT_HOST`, `docker compose up -d`, create the superuser, create three users, create project `gt-blind` from `gt_v0_2.json`, and connect over Tailscale. State that no serverless or auto annotation component is installed on this instance.

Test: one person on another laptop opens the host address and logs in.

## T3. Quick inventory

Input: footage root (read only). Reuse `scripts/footage/audit_footage.py` (metadata only) and `scripts/footage/prescreen_footage.py` (keyframe change, no frames saved).

Output: `runs/gt/inventory/files.csv` with one row per video file: camera code (F01 to F10, same rule as the audit), room (from `configs/timetable/seecs_rooms.csv`), date, start and end time from the file name stamp, duration from the container, frame rate, size, decodable (yes or no), frozen_fraction (share of keyframe pairs with near zero change), black_fraction, class (clean, partially_usable, unusable; rule: undecodable or frozen_fraction above 0.95 or black_fraction above 0.95 is unusable; frozen or black stretches over 60 seconds make it partially_usable), and usable_ranges (list of start and end seconds). Also `runs/gt/inventory/coverage.csv`: camera by date by hour, minutes usable.

Test: CR7 files known to show one frozen image are classed unusable; spot check five random files by eye.

## T4. Offering table

Input: `data/Timetable/[Fall 2026] [UG Time Table w.e.f 07 Sep 2026] (2).xlsx` (one sheet per section; a TIME / DAYS grid whose cells hold "Course (Room)" lines; teacher assignments are elsewhere on each sheet, locate them).

Output: `configs/timetable/seecs_offerings_fall2026.csv` with columns room, weekday, start, end, section, course_code, course_title, teacher. Keep only rooms CR-01 to CR-07 UG Block, written as CR1 to CR7. Handle Friday's different timings. Keep many to many: one teacher many courses, one course many teachers by section.

Test: compare 10 random rows with the workbook by hand; confirm no two sections share a room and slot in CR1 to CR7.

## T5. Overlap table and camera links

Input: `runs/gt/inventory/files.csv`, and `configs/sites/campus_camera_links.yaml` (create it with placeholders: which camera codes are entrance, corridor, and which classroom doors each corridor leads to; the team fills the codes).

Output: `runs/gt/overlaps.csv`: date, camera pair, overlap start, overlap end, near_changeover (yes if within 10 minutes of a timetable slot boundary). Candidate trajectory windows are 10 minutes wide, centred on changeovers.

Test: every listed overlap is inside both cameras' usable ranges.

## T6. Seeded schedule

Inputs: inventory, offerings, overlaps, and parameters: `--annotators Tamkeen,Sana,Furqan`, `--heldout-room` (team choice), `--test-week` (latest usable week by default), `--dense-classroom 45 --dense-corridor 30 --sessions 18 --per-person-sessions 7 --trajectory-windows 6 --double-fraction 0.15 --seed`.

Rules (plan section 6):
1. Only usable ranges.
2. Rooms about equal; weekday, time band (morning before 11:00, midday 11:00 to 14:00, afternoon after 14:00) and class quarter about equal; every timetabled section at least once.
3. For each selected session: one quarter in rotation, clip start uniform at random inside that quarter, clip length 30 seconds.
4. Several dense clips nested inside session-tier sessions.
5. Strata: uniform (most clips) and targeted (crowds, low light, covered attire; may use detector box counts or inventory brightness to choose, never to label).
6. About 15 percent of dense clips get a second, blind assignee who is a different person.
7. Rooms, weekdays and time bands rotate across annotators; a whole session (its session log and nested clips) has one owner.
8. Split column: train, val or test by week; the held-out room is always test.

Output: `runs/gt/schedule.csv`: item_id, type (dense, session, trajectory, double), camera, room, date, start, end, quarter, section, course, stratum, split, assignee, double_of, session_id.

Test: print balance tables (count by room, weekday, band, quarter, annotator, split) and check that no item falls outside a usable range.

## T7. Clip cutter

Input: schedule and footage root (read only). Output: `runs/gt/clips/<item_id>.mp4` plus `<item_id>.json` (source file, offset seconds, on-screen start time, duration). Cut accurately by re-encoding to H.264 with `-preset veryfast -crf 20`, keep the original frame rate, keep the on-screen timestamp visible (no cropping). Session items are not cut; they are watched from the source file with its offsets.

Test: for three clips, the on-screen clock at frame 0 matches the scheduled start (within the camera's offset).

## T8. Crop export (runs after each finished session, not at the end)

Input: a CVAT export ("CVAT for video 1.1" XML) and its clip. Output: three to five crops per local ID into `<gallery_root>/<session_id>/<local_id>_<n>.jpg`, choosing frames where visibility is visible, then largest box, then least overlap with other boxes; plus `meta.csv` with date, camera, session, local ID, frame, visibility, box. `gallery_root` is a Google Drive synced folder passed as an argument.

Test: crops for one labelled clip look right by eye.

## T9. Sheet templates

Output in `docs/gt/templates/` as CSV headers ready to import into Google Sheets:
- `tracker.csv`: item_id, type, assignee, status (not started, in progress, done, double-labelled, adjudicated), start_time, end_time, minutes, guideline_version, link, notes
- `session_log.csv`: session_id, local_id, time_hhmmss, direction (in, out), seat, annotator
- `session_checks.csv`: session_id, time_hhmmss, phones_visible, heads_down, people_visible, annotator
- `session_person_checks.csv`: session_id, time_hhmmss, local_id, activity, annotator
- `scene_quarters.csv`: session_id, quarter, room_state, lighting, quality, description, annotator
- `ledger.csv`: global_id, issued_by, date, first_session
- `mapping.csv`: session_id, local_id, global_id, status (confirmed, possible, new), linked_by, date, assisted, helper_model, perceived_gender, role, role_evidence, evidence_note, mapping_version
- `aliases.csv`: old_global_id, kept_global_id, reason, date
- `possible_queue.csv`: session_a, local_a, session_b, local_b, candidate_global_id, reason, sections, resolved
- `anchor_checks.csv`: date, camera_pair, anchor_description, time_cam_a, time_cam_b, walk_seconds, offset_estimate, window_accepted, note

## Deferred until after Monday

Export validation script (reject perception labels from a model or condition B), duplicate global ID check, leak check against detector boxes, platform import of the sheets, model assisted identity shortlist, Latin square bypass and blind mode in `cvat-push`, OCR of on-screen clocks and offsets, motion recording detection.
