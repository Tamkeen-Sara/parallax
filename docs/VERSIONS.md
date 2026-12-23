# Versions and decisions

Parallax is tracked in versions. Each version is a milestone of the project with a git tag on the
commit that closes it, so it can be checked out, compared and shown on GitHub. Team decisions are
numbered (DEC-01, DEC-02 and so on) and belong to the version in which they took effect. Older
documents and commit messages name decisions and changes by date; the two tables below map every
date to its version and decision number, so nothing is lost.

Work log entries keep their own date and time, as the owner's work log rule requires, and are
grouped under the version they belong to.

## Versions

| Version | Name | Dates | Tag commit | What it delivered |
|---|---|---|---|---|
| v0.1 | Foundations | 5 to 16 October 2026 | `6844e14` | The repository and the spine (schemas, store, hash chained log, bundle registry), the first Kaggle notebooks for Modules 1 to 3, the perception cache and the first Module 2 consolidation. |
| v0.2 | Platform build | 9 to 16 November 2026 | `88a6167` | The Master Plan team agreement, strict real models mode, the campus video run, the local reasoning agent and vision re-rank, the automatic annotation pipeline with the CVAT round trip, gait routing and the companion prior, and the project guide. |
| v0.3 | Ground truth groundwork | 24 November to 6 December 2026 | `394b9b7` | The ground truth sprint build specification and annotator guide, 5 fps clips, gallery crops per local id and the timetable offerings with teachers kept out of git. |
| v0.4 | Phase A | 7 to 13 December 2026 | `54393dd` | Phase A of `docs/mvp/PHASE_A_SPEC.md`: persistent identities, deterministic replay, the recorded results (C2, C7, C9, C10, P4), the search attributes gate suite, security fixes and the licence register. |
| v0.5 | Mid defense (FYP-I) | 14 to 18 December 2026 | `3431199` | The campus sites moved onto PostgreSQL, the campus analytics, the evaluation dashboards and the demo polish shown at the mid defense on 18 December 2026. |
| v0.6 | Live campus demo | 21 to 24 December 2026 | the merge of pull request #9 | The live wall's boxes and frame rate, faster evidence clips, real time on looped replays, attendance by head count and identified people, teacher names per class and their links to person ids (DEC-12, DEC-13), behaviour labels from the local vision model with the teacher chosen on the whole frame, phone use first seen by the vision model on a crop of the person and confirmed by a second look, class modes that set a phone alert's severity, search read by the local reasoning model with stored descriptions and a sex check, the face channel, a first campus calibration of Module 2, fewer split ids and a camera topology that rules out impossible hops. |

## Decisions

| Decision | Version | Date | What was decided | Recorded in |
|---|---|---|---|---|
| DEC-01 | v0.2 | 28 October 2026 | The agent is a reasoning model run locally (Qwen3 family) with Qwen3-VL-2B on the lab network as its eyes; hosted APIs stay an optional experiment on public data. | CLAUDE.md, fixed decisions |
| DEC-02 | v0.2 | 9 November 2026 | Master Plan section 15: team ownership of modules and pipelines. | CLAUDE.md, team and ownership |
| DEC-03 | v0.3 | 6 December 2026 | Face recognition is allowed as one identity channel of Module 2; identities stay pseudonymous. | CLAUDE.md rule 4 and fixed decisions |
| DEC-04 | v0.4 | 7 December 2026 | Alert push through Firebase is allowed on a campus site as a content-free notification only. | CLAUDE.md rule 3, `parallax/alerts/delivery.py` |
| DEC-05 | v0.4 | 8 December 2026 | Campus footage, frames and crops may be used in visual and design work. | CLAUDE.md rule 3 |
| DEC-06 | v0.4 | 13 December 2026 | The M1 and M3 blocker decisions are accepted. | `docs/mvp/BLOCKERS.md` |
| DEC-07 | v0.5 | 14 and 15 December 2026 | Campus batch jobs may run on Kaggle with private datasets deleted after use. Withdrawn by DEC-10. | `docs/reference for mid defence/CLAUDE.md` |
| DEC-08 | v0.5 | 15 December 2026 | Ethics coverage, licence use for research, the second institution as the generalisation test set, the ground truth release v1 freeze, the mid defense as the FYP-I demonstration, the P3 blocker decision, the site A P4 thresholds and the travel time prior kept off. | CLAUDE.md, `docs/mvp/BLOCKERS.md`, `results/README.md` |
| DEC-09 | v0.5 | 16 December 2026 | Module 2 keeps the CHIRLA-tuned appearance bundle for the demo and reports the surveillance and clothing change models side by side. | CLAUDE.md |
| DEC-10 | v0.5 | 18 December 2026 | Campus data is processed and trained only on the lab GPU workstation; Kaggle and Hugging Face are for public data only. Replaces DEC-07. | CLAUDE.md rule 3 |
| DEC-11 | v0.6 | 21 December 2026 | Module 3 search may match a person's sex; the attribute is marked less reliable. | CLAUDE.md |
| DEC-12 | v0.6 | 23 December 2026 | Teacher names from the published timetable are shown with each class across the platform. | CLAUDE.md |
| DEC-13 | v0.6 | 24 December 2026 | A teacher's name may be linked to the person id labelled teacher in that teacher's classes, shown with that id and searched by name; links carry their evidence and can be confirmed or rejected; students are never named. | CLAUDE.md rule 4 |

New decisions take the next number and the version in progress, and are added here and in CLAUDE.md
in the same commit.
