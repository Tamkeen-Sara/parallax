# Annotator guide, ground truth sprint (v0, before calibration)

Read this whole page before calibration. After calibration it becomes v1; every later rule change bumps the version, and you write the version in the tracker for each item.

## Your daily loop

1. Open the tracker sheet and take your next item (type, camera, date, time, link).
2. Write the start time in the tracker.
3. Label it (rules below). Dense clips in CVAT project `gt-blind`; session items in the session sheets while watching the source video with its on-screen clock.
4. Export from CVAT to the shared Drive folder for that item, in **both** formats: "CVAT for video 1.1" (boxes and tracks) and "CVAT for images 1.1" (the `scene` and `notable` tags, which the video format does not contain). The command `python scripts/gt/export_task.py --task <item id> --out "<Drive folder>/exports"` downloads both.
5. Write the end time and set status to done. Questions go in the shared questions list, not in your head.
6. Breaks every 90 minutes. Classroom clips in the morning.

A whole session is yours: label its dense clips first (they fix the local IDs and clothing), then its session log with the same local IDs.

## Never (contamination rules)

- Never run or look at any detector, tracker or model output on footage you are labelling.
- Never import boxes or tracks into `gt-blind`. Draw everything yourself.
- Never look at the other copy of a double-labelled clip.
- Never edit, move or delete anything in the footage folder.

## Frame level

- Box what is **visible**, not where hidden body parts would be.
- **Every person whose head is visible gets a box, however small or far back.** Do not skip back rows.
- People seen through a door or window, reflections, people on a slide or poster: draw an `ignore` box, not a person.
- `visibility` is judged on **head and torso only**: visible (both clear), partly_hidden (head clear, torso partly blocked), mostly_hidden (only the head or part of it). Legs behind a desk do not count.
- Keyframes: classrooms every 2 seconds, corridors every 0.5 to 1 second, plus whenever someone moves noticeably. Check and adjust every box on each keyframe.
- Objects: box bags, backpacks (owner's local ID if clear) and laptops. Do not box phones, chairs or desks.

## Appearance level (set once per track)

- `local_id`: P1, P2, ... unique within the session. Reuse the same ID for the same person in every clip of that session.
- Garment types describe the **inner** garment. If an outer layer hides that body region: `covered_by_outer`. If a desk, a person or poor resolution hides it: `cannot_see`.
- Colours describe the **outermost visible layer**. If two colours show, the larger visible area wins.
- Abaya and chador go only under `outer_layer`. A dupatta over the shoulders or an open jacket does not hide the garment underneath.
- `face_covering`: none, partial, full, or cannot_see.
- `description`: one plain sentence a search user might type, using local words (kameez, shalwar, dupatta, abaya).

## Behaviour (changes over time)

- `posture`: sitting, standing, walking, running.
- `activity`: one value only, by priority: using_phone > using_laptop > writing > reading > hand_raised > talking > head_down > none. A head-down student with a visible phone is using_phone.
- Teacher: at_board, writing_on_board, presenting (pointing at board or screen), explaining (standing, facing the class, gesturing, not writing). No audio: judge only what you see.

## Scene (one `scene` tag per clip, frame 0)

- `room_state` is what you see, not what the timetable says.
- `lighting` and `quality` as they look in this clip.
- Write one or two sentences of scene description in the tracker notes (test-week items: from scratch).

## Notable

If anything looks odd, add a `notable` tag at its first frame with its end time, a family (safety, movement, object, policy, other) and one sentence. Rare is fine; do not invent.

## Session items (sheets)

- Entry or exit: local ID, time from the on-screen clock to the second, in or out, seat if known.
- Every 2 minutes: phones visible, heads down, people visible (whole class, no IDs). On sessions marked per-person: each visible local ID's activity.
- One scene row per class quarter.

## Identity (curator only)

Annotators never assign global IDs. The curator links local IDs to global IDs in the registry sheet each evening using the session's crops: confirmed, possible or new. When unsure, choose possible.

## When unsure

Pick the closer rule, mark the item in the tracker notes, and add the case to the questions list. The evening sync turns each question into a written rule.
