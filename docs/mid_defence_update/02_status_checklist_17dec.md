# Status checklist: your 15 December plan against the real state tonight (17 December, evening)

Your own `Parallax project and mid defense checklist.docx` from 15 December is the real source of
truth here; this file only tracks what moved since then, using git history, `worklog.md`, today's
`results/MID_DEFENCE_STATUS.md`, and the actual `results/*.json` files as evidence. Nothing below
is invented; each line names the commit or file it comes from.

## What moved since the 15 December checklist, with evidence

| Checklist item | 15 Dec status | Tonight (17 Dec) | Evidence |
|---|---|---|---|
| Full campus run end to end | Open (MD) | Partly: the six-camera perception cache for campus_gpu (17 Sep, 09:30 to 10:30, 6 cameras) is built and the site now serves from it on PostgreSQL. Agent cases, the web app and alerts run on it. Module 2 identity accuracy on it is still unmeasured (no site calibration yet, see below). | `MID_DEFENCE_STATUS.md`, worklog 12:15 to 13:20 entries |
| UG corridor whole-day occupancy (addendum 3) | Not started | Done: 6,749 frames, 10,223 person boxes, 5,051 s run, busiest minute bucket 204 people, detection and tracking only, no identity channel | worklog "13:10", `scripts/ug_occupancy_report.py` |
| Score pipeline labels against D001 and D006 (pilot) | Open (MD) | Done as a pilot: pooled precision 0.8204, pooled recall 0.6023; split by coverage level (open 72 people, partial 18, full 1, marked insufficient); detection, identity-within-clip and attribute agreement all scored | `results/gt_pilot_d001_d006.json` |
| Re-run the fixed identity-pair judge on 600 public pairs | Open (MD) | Done: agreement 0.617, false accept rate 0.585 on the 461 pairs with gold; the drop from 10 November is a harder pair mix, not a changed judge (50 of 52 shared pairs got the same label both runs) | worklog `70625d1`, 15 Dec checklist Part 2 |
| Global identity linking for D001 and D006 | Open (MD) | Partly: a model-assisted shortlist exists (top 15 whole-matrix candidates per clip pair), not yet reviewed by a person, and explicitly not a measured accuracy number | worklog "08:45" |
| CR2 cross-day link, 17 against 18 September | Open (addendum 2) | Partly: 18 September start time read by hand (`00010007195000000`, 11:05:03 AM), 15 candidate cross-day links proposed (similarity 0.972 to 0.985), explicitly labelled proposed only, no ground truth | worklog "07:35", "11:30" |
| Prometheus and Grafana first real run | Open (MD) | Code merged (Pushgateway publisher, Model quality dashboard, `/metrics` scrape job, alert rules) and the eval pipeline now actually feeds it (`parallax eval run --pushgateway`). The containers themselves have not run on this machine: Docker is not installed here, confirmed this session (`docker --version` returns command not found). This is a real, stateable gap, not a forgotten task. | commits `0b0a5cf`, `659af8d`, `4596048`, `1ffce6e`, `dcc9516`; this session's Docker check |
| Firebase push test | Open: "needs you" | Still open: code and the five rules are ready (`0a7ebb8`); needs a person signed in as `adm01` through the tunnel to press the test buttons | `OPEN ITEMS FROM PREVIOUS CLAUDE CODE.txt` |
| V-JEPA campus run | Open (MD) | Still open: `scripts/jepa/vjepa_campus.py` is written and unit-tested (picks 6,054 clips on the real inventory), but no `results/*jepa*` file exists yet. No campus normality numbers to report tonight. | file check: no jepa result file in `results/` |
| Agent case suite (32 cases, RQ3) | Built, needs lab GPU | Still open: built and committed (`a4dcab7`), not yet run against Qwen3-8B on the lab GPU | `OPEN ITEMS FROM PREVIOUS CLAUDE CODE.txt` |
| campus_gpu site calibration | Not tracked as its own item on 15 Dec | New, found today: campus_gpu has never been site-calibrated (every one of its tracklets has an empty `gt_identity`), so Module 2 runs on CHIRLA's generic thresholds on this site, and the site file had no spatial section, so nothing blocked an instant jump between non-adjacent rooms. A conservative, hand-authored 12-second transit floor is now wired in as a stopgap, explicitly written up as a stopgap, not a fix or a result. | worklog "15:05" |
| Full test suite | 837 passed (earlier in the week, no GPU job running) | 727 passed, 3 skipped, 122 deselected, 1 failed this morning while the GPU job was also running; the one failure passes alone and is treated as a load-timing flake, not a regression | `MID_DEFENCE_STATUS.md` |

## A naming trap to avoid on slides and in the SRS or SDS text

Three different things are all informally called "campus" in this repo, and conflating them in
front of the committee would read as either confused or as overstating what was measured:

1. **The real SEECS campus footage and the `campus_gpu` site** that serves it: the six-camera
   perception cache, the cross-day CR2 work, the UG corridor occupancy report, and the D001/D006
   ground truth pilot are all genuinely on this.
2. **The public demo site literally named `campus`** (`configs/sites/campus.yaml`,
   `data_class: public`): CHIRLA office cameras plus CUHK Avenue, used in `results/agent_campus.json`
   and `results/module2_campus.json`. These are real, honest numbers, but they are public-data
   numbers, not real campus numbers, despite the file and site name.
3. **`campus_real` / `campus_real_live`** (`configs/sites/`): also `data_class: campus`, point at
   real footage, distinct from `campus_gpu`.

When you write the claims slide or the SRS measured-behaviour tables, name the site id next to
every number (`campus_gpu`, `campus` the public demo, `meva_a`, `chirla_b`), not just the word
"campus". This is the single easiest thing for a supervisor to catch as overstatement, and the
easiest thing to get right.

## Mapping to SRS and SDS sections

The SRS and SDS already carry the restructured section headings from your 15 December work (they
are not the old proposal-era documents), including an SDS "Changes since the proposal defense"
section and per-module sections that already name the real components (face channel, local agent,
V-JEPA). What follows is what each section needs filled in or corrected tonight, not a rewrite of
the structure.

| Section | Current state (from the live document headings) | What to update tonight |
|---|---|---|
| SDS 2.1 Platform and agent | Section exists | Confirm it states plainly: face recognition is in (6 Dec decision), the external hosted agent is replaced by a local Qwen3 model with Qwen3-VL-2B vision (28 Oct decision), both as changes from the proposal, not silent corrections |
| SDS 2.2 Modules | Section exists | Add: gait moved to a research-only ablation, not a product component; face channel added to Module 2; the clothing-change weakness (MEVID rank-1 3.5 to 6.0 percent across outfits) stays an open problem, not hidden |
| SDS 2.3 Data, annotation and evaluation | Section exists | Add: second institution not deferred, it is the generalisation test set, labelled after the mid defence; ground truth so far is two 30-second clips, local ids only, no cross-camera linking confirmed yet |
| SDS 4.2 Measured behaviour on public sites | Section exists | Needs the `campus_gpu` six-camera run and the UG corridor occupancy numbers added as a new subsection, clearly separated from the public-site numbers already there, per the naming note above |
| SDS 8.3 Site A gate results | Names a specific run id already | Add the 17 December Pushgateway and Model quality dashboard change, and state plainly that the dashboard panels have never been read from a running Prometheus and Grafana instance on this machine |
| SDS 5.4 Scene normality with V-JEPA 2 | Section exists | State plainly: script built and unit-tested on the real footage inventory, no normality scores produced yet; this is the one item most likely to still be open at the defence itself |
| SDS 7.3 Annotation pipeline (machine proposals) | Section exists | Add the pilot scoring numbers (precision 0.8204, recall 0.6023 pooled, by coverage level) as the first campus-side measurement of this pipeline, explicitly marked pilot, not a gate result |
| SRS 4.3 Module 2 (M2) | Section exists | Add the face channel requirement text and the pseudonymous-id requirement explicitly, since face recognition is a scope change from the proposal that needs its own requirement line, not just a mention in prose |
| SRS 4.12 Scene normality with V-JEPA (JP) | Section exists | Mark every requirement under this heading as "designed, not yet measured" rather than leaving the reader to infer it |
| SRS 5.3 Security and privacy requirements | Section exists | Confirm it states the campus egress refusal (`check_egress`) and the content-free push notification rule (7 Dec decision) as hard requirements, each with its own requirement id |
| SRS 7.2 Requirements traceability summary | Section exists, this is the section the rubric is really asking about | This is empty or thin right now; this is exactly what a requirement-to-test coverage matrix should feed, see the test plan work from earlier tonight |

The SRS already defines 96 numbered requirement ids (`FR-AG-1..9`, `FR-M2-1..9`, `NFR-SEC-1..7`,
and so on, confirmed by a direct scan of the document). Section 7.2 is where those ids should be
checked off against what actually runs and what is tested, which is the traceability matrix work
already scoped in the test plan discussion.
