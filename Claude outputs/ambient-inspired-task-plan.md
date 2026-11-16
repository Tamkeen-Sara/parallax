# Parallax: Ambient-inspired task plan (10 November 2026)

Status: proposal for team discussion. Nothing here changes the binding decisions of 28 October 2026. Owners follow the current role split (Tamkeen: Module 2, live pipeline, agent and evidence board. Sana: Module 1, data, annotation, training, activity log. Furqan: Module 3, backend, web app, alerts, evaluation suites).

Reading guide. Claude Design means visual and interaction design work (layout, components, states, tokens). Claude Code means functionality, data, tests and wiring. Every task lists the problem, what to do, who, how, the split between the two, the acceptance test and the dependencies.

Hard rules that apply to every task (from CLAUDE.md): the footage folder is read only, no campus pixels or text leave the lab network, no names or face recognition, no emotion or intent inference, no scripted or stand-in numbers reported as results, no em dashes, en dashes or emojis in code, comments, docs or UI text.

## Priority tiers against the capacity limit

The plan already needs about 169 person-weeks against 54 to 63 available, so this list must not grow the plan silently. Suggested tiers:

- Tier A, cheap and unlocks evidence: T5 (labels), T6 (normal-footage analytics), T2 (overlay), T3 (search UX), T10 (site split).
- Tier B, useful once Tier A is stable: T7 (zones and break-window rules), T8 (review queue), T1 (console polish), T4 (trace stepper).
- Tier C, gated by ethics approval: T9 (staged events).
- Proposals only, not in the plan: PR1, PR2, PR3.

If time runs short, cut in this order: PR items (already out), T4, T1 polish, T9 beyond one staged session, T7 beyond the break-window rule.

## Task 1: Ambient-inspired operator console

Problem. The current screens work but do not yet tell an operator what needs attention. Ambient's strongest ideas for us are the personal video wall, alert cards with tag chips, an under-review lane, verdict chips with reasons, and funnel counters. We lack real anomalies, so the console must show value on normal footage too.

What to do. Rework Live and Cases around: a left rail, a camera wall with per-camera status, alert cards with tag chips, an Under review lane for items the agent abstained on, verdict chips that show the reason, and a funnel strip (events seen, auto-cleared, sent to review) always paired with the audit-sample miss estimate so the cleared percentage is never shown alone.

Who. Furqan (frontend), with Tamkeen for the agent and verdict fields.

How. Reuse the existing theme tokens in `docs/UI.md`. Build components first with fixtures, then bind to `/api` endpoints.

Claude Design. Card, chip, lane and funnel components in all three themes, empty states, dense and relaxed density, keyboard focus states, a one-page spec of spacing and type.

Claude Code. API fields for verdict, reason, abstention flag and funnel counts. Component tests. Keep the Review keyboard map unchanged.

Acceptance. An operator can see, without opening a case, which items are cleared, under review or alerted, and the funnel always shows the audit estimate next to the cleared count.

Depends on. T6 for real counts, T8 for the review lane.

## Task 2: Boxes and skeletons for operators and annotators

Problem. Operators and annotators need to see what the system saw. Burning boxes into video would destroy the original and create a second copy of campus pixels.

What to do. Draw tracks, labels, zone outlines and optional skeletons as a canvas overlay from sidecar track data. Never write into the video.

Who. Furqan with Sana (annotation screens) and Tamkeen (track and pose fields).

How. One overlay component with toggles for boxes, ids, labels, zones and skeleton. Colour by track id with a colour-blind safe palette. Reads sidecar tracks by `(video_id, start_s, end_s)`.

Claude Design. Overlay styling, toggles, legend, contrast rules over bright and dark footage, a per-role default (operator sees ids and zones, annotator sees boxes and chips).

Claude Code. Sidecar endpoint, frame-accurate sync with the player, performance check at 10 cameras, a test that no endpoint writes pixels.

Acceptance. Toggling overlays never changes the stored video, and the overlay stays aligned within one frame during scrubbing.

Depends on. Existing perception outputs.

## Task 3: Search with free text, suggestions, parsed chips and click-to-search

Problem. Operators must be able to type anything. Keywords are only suggestions. Module 3 should also work from a click: select a person in the video and search for them elsewhere.

What to do. Free-text box that always runs. A suggestion list from the observed vocabulary. After a query, show how it was parsed as editable chips so the operator sees what the system understood. Faceted filters with counts. Click a tracklet to cut the crop and run a Module 2 retrieval, shown as a ranked strip with evidence badges.

Who. Furqan (UI and Module 3), Tamkeen (Module 2 retrieval from a tracklet).

How. Parser never rejects a query. Unparsed words stay as plain text terms. Log every query and every chip edit to the event log for later study.

Claude Design. Search bar, suggestion popover, chip editor, facet panel, result strip, the click-to-select interaction on the video.

Claude Code. Query logging, tracklet-to-crop endpoint, retrieval call with abstention shown honestly (known, unknown, ambiguous), tests that arbitrary free text returns results or an explicit empty state.

Acceptance. Any string can be searched, chips reflect the parse, and the tracklet search returns pseudonymous ids only.

Depends on. Module 2 gallery, T2 for the click target.

## Task 4: Evidence-board trace stepper with measured latency

Problem. The agent's reasoning is auditable in the log but not easy to read. Ambient shows a per-step trace. We can do better because we log each step.

What to do. A stepper that shows each agent step, the evidence cited, and measured latency per step. Add a comparison view of the scripted planner versus the local model, with the scripted planner clearly labelled as a stand-in.

Who. Tamkeen (agent data), Furqan (view).

How. Read from the hash-chained log. Latency comes from real timestamps, never estimates.

Claude Design. Stepper layout, evidence badges, the visual treatment that marks stand-in output.

Claude Code. Per-step timing fields, replay link, a test that the stepper rebuilds from the log alone.

Acceptance. Any case replays from the log and the stepper matches the stored chain.

Depends on. Local Qwen3 run (otherwise only the labelled scripted planner is available).

## Task 5: Label schema v0.2 for campus events

Problem. The label schema (v0.1) covers harm classes such as fall, fight and loitering. The campus footage is mostly classrooms and corridors, where the realistic events are routine: running to class, crowded corridors at class change, door crossings, after-hours presence, static objects, and unusual-for-this-camera events.

What to do. Add these as event types in `docs/LABELS.md`, bump the schema version, and write the migration. Keep `concealing_attire` a stratum only.

Who. Sana.

How. Write each label with a definition, positive and negative examples and a decision rule an annotator can follow in under ten seconds. Pilot with two annotators on a small sample and measure agreement before freezing.

Claude Design. Label chip colours and icons that stay distinguishable in all three themes.

Claude Code. Schema migration, validator, updated annotation UI chips, tests for old-version files.

Acceptance. Old labels still load, new labels validate, and a pilot agreement figure is recorded before the version is frozen.

Depends on. None. Do this first.

## Task 6: Normal-footage analytics and per-camera baselines

Problem. We do not know whether real anomalies exist in the two weeks of footage. Normal-footage analytics give value either way and feed the unusual-for-this-camera idea.

What to do. Compute occupancy, flow, dwell, class-change crowding, door crossings, after-hours presence and static objects per camera per hour. Build a per-camera per-hour baseline and flag departures. Keep the output reviewable by a person.

Who. Sana (data pipeline), with Tamkeen for tracking outputs.

How. CPU friendly, read only, resumable, with the footage snapshot check before and after. Work from the footage index and the per-camera clock offsets, never from file names. Report counts only, no identities.

Claude Design. Baseline charts (small multiples per camera), a calendar heatmap, the visual form of a departure.

Claude Code. Batch job, resumable state, snapshot guard, tests that an output path inside the footage root is refused.

Acceptance. A full run leaves the footage tree unchanged (snapshot equal) and produces a baseline file per camera.

Depends on. Footage index, T5 for names.

## Task 7: Zone polygons, break-window template and rule engine

Problem. The campus has rules that a detector cannot learn: for example no sitting in a classroom at break time. These are cheap, auditable events that exist in normal footage.

What to do. Admin draws zone polygons per camera. Rules are data: zone, time window, dwell threshold, action. Ship a break-window template the admin fills in. The rule engine raises an event whose title shows the rule and its parameters.

Who. Tamkeen (rule engine in the live pipeline), Furqan (admin zone UI).

How. Rules are stored as data, versioned and logged. Every raised event cites the rule version. Rules never exempt a person and never downgrade a confirmed harm alert.

Claude Design. Zone drawing tool, rule editor, break-window template, rule preview on a sample frame.

Claude Code. Rule schema and evaluator, replay over past footage for testing a rule, unit tests with synthetic tracks.

Acceptance. Replaying a rule over a stored day reproduces the same events, and an edit to a rule creates a new version in the log.

Depends on. Zone data per camera, T6 for dwell. The timetable-dependent rule (no class scheduled) is PR2, not this task.

## Task 8: Review queue with contact sheets and an audit sample

Problem. Operators cannot review thousands of events. We need a short queue of unusual-for-this-camera events and a way to estimate what the automation misses.

What to do. A queue of contact sheets with a three-way verdict (notable, benign, unclear). Add a hidden audit sample drawn from cleared events so the miss rate is measured, not assumed. Evaluate by alert budget (how many reviews per day).

Who. Sana (queue logic, sampling), Furqan (UI).

How. Random audit sample with a fixed seed recorded in the log. Report the audit estimate with a confidence interval.

Claude Design. Contact sheet grid, verdict bar, keyboard flow.

Claude Code. Queue endpoints, sampler, verdict storage, a test that audit items are indistinguishable from normal queue items in the UI.

Acceptance. The miss-rate estimate and its interval appear next to the cleared count.

Depends on. T5, T6.

## Task 9: Staged events and evaluation protocol

Problem. Without real anomalies we need controlled events to test detectors and rules.

What to do. Record a small set of staged events with consenting adult volunteers at SEECS only (running, crowding, after-hours entry, abandoned bag, a staged fall). The second site is excluded from staging, because minors are likely present there.

Who. Sana (protocol and labelling), Tamkeen (evaluation), supervisor sign-off.

How. Written script per event, consent forms, a recorded ethics amendment before any recording. Freeze the protocol and splits before labelling.

Claude Design. Consent and instruction sheet layout.

Claude Code. Event manifest, evaluation script, leakage check between staged and normal footage.

Acceptance. Ethics amendment approved, protocol frozen, evaluation reproduces from the manifest.

Depends on. Ethics approval. This is on the critical path and should start now.

## Task 10: Marketing site and platform split

Problem. Today the hero page, sign-in and platform live in one app. Real products keep a public marketing site separate from the product.

Recommendation. Two surfaces, one repository.

- A static marketing site: product story, architecture picture, team, publications, contact. No login, no data connection, no analytics that send data out.
- The platform on the lab network with its own branded sign-in page. It is not exposed to the internet, which matches the no-cloud rule and the on-premise design.

Reasons. The audiences differ (visitors versus operators). The release cadence differs. Security is simpler when the public site has no path to the platform. The app bundle should not ship on a public host. Shared theme tokens can be a small shared package so both look consistent.

Content caution. Public screenshots must use synthetic footage from `parallax demo footage` or clips whose terms allow redistribution. CHIRLA is gated and Avenue is research only, so do not show frames from either on the public site. Never show campus footage.

Who. Furqan (split and build), Tamkeen (content on architecture), Claude Design for the site.

How. Move `frontend/src/pages/public/*` and `landing.css` into a separate small project (for example `site/`). The app keeps `/signin` and routes `/` to sign-in or Live. The marketing "Request access" button is a contact form or email, not a link into the platform.

Claude Design. Marketing site layout, hero, architecture visual, sign-in page that matches the platform theme.

Claude Code. Project split, shared tokens package, build scripts for both, a test that the app bundle contains no marketing assets and the site contains no app code.

Acceptance. The site builds and serves with no backend, the app serves only on the lab network, and `/` in the app never shows the marketing page.

Depends on. None.

## Proposals only (not in the plan)

These need a team decision, ethics review and a safe design before any work. They are listed so the decision is explicit.

### PR1: Operator-assigned role labels

Problem. Alerts read differently for a cleaner, a student and a faculty member.
Proposal. The operator, not the system, attaches a role label to a pseudonymous id, with a note. The label is used only to rank or filter review, never to exempt anyone or downgrade a harm alert.
Who and split. Furqan (UI), Tamkeen (field in the store). Claude Design does the label chip and the edit flow. Claude Code does storage, an audit trail in the log, and the rule that role never changes a verdict.
Risk. A label is a claim about a person. Keep it editable, logged and removable.

### PR2: Timetable ingestion and "no class scheduled" rules

Problem. Sitting in a classroom while no class is scheduled is a campus rule, and the timetable exists.
Proposal. Import the timetable as session intervals per room, and let rules refer to scheduled or unscheduled periods.
Open questions for the user. Format of the timetable, whether it covers both sites, how often it is wrong (swaps, cancellations).
Who and split. Tamkeen (rules), Sana (ingestion). Claude Design builds a timetable import screen and a room-day view. Claude Code builds parsing, validation and the interval join.
Research value. Measuring how often the timetable disagrees with observed use is a possible short paper (see the research audit).

### PR3: Behavioural role estimate per episode

Problem. Staff tend to sit outside classes and enter occasionally, students carry bags and sit, faculty teach in a recognisable pattern.
Proposal. Estimate a role per episode (not per person) from behaviour, weakly supervised from the timetable, used only for ranking.
Recommendation. Do not build this now. The audit found it hard to publish and ethically risky (biometric categorisation of people by group, labels for real people, minors at the second site). If role-like context is needed, count people present during a scheduled session and keep no per-person role.
