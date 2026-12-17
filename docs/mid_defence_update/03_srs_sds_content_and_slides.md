# Drafted content: SRS and SDS sections, and the "work since proposal defence" slide

Everything here is a draft for you to rewrite in your own words before it goes into the actual
SRS, SDS or deck. The FYP similarity and AI-check rule means none of this prose should be pasted
in verbatim; use it as the factual skeleton and write your own sentences around it.

---

## A. "Work since proposal defence" (for the mid defence slides)

This is the section you asked for separately, built to stand on its own as 3 to 5 slides. It only
states what the real evidence in `results/`, `worklog.md` and the git history supports.

### Slide: what changed in scope since the proposal, and why

- **Face recognition added as an identity channel** (decision, 6 December 2026). The proposal said
  no face recognition; the team decided faces are one channel among several (appearance, gait,
  face), fused with the others, never used alone, and every identity stays pseudonymous (`P17`
  style) everywhere in the platform. Any mapping to a real name stays on the lab machine only.
- **The reasoning agent moved from a hosted API to a local model** (decision, 28 October 2026).
  Qwen3 behind an OpenAI-compatible server on the lab workstation, with Qwen3-VL-2B as its vision
  tool on the lab network. Hosted APIs (Anthropic, Groq) remain only as an optional ablation on
  public data, off by default, and refused outright on any campus site.
- **Gait moved from a product component to a research-only ablation.** SkeletonGait is licensed
  for academic use only, so the product build refuses it; the research build (what the FYP uses)
  may still load it, and it is reported as an ablation, not a claim the live system depends on.
- **The second institution is not deferred, it is the generalisation test set.** After this
  defence its footage is labelled with the same semi-automatic and automatic pipeline, and the
  system (built and tuned on SEECS ground truth) is evaluated on it cold, which is a cleaner test
  of RQ2 than training on both sites together would be.
- **Kaggle now runs approved campus batch jobs**, not only public-data training (decision, 14 to
  15 December 2026, agreed by the supervisor). The batch job runs in a private dataset deleted
  after use; the live platform and the agent still refuse every model host outside the lab network
  on a campus site, so this is a separate, narrower exception, not a change to that rule.

### Slide: what is built and running end to end

- All four pipelines (data, training, live, evaluation) run end to end on two public sites (MEVA
  site A, CHIRLA site B) and the platform has been served against real SEECS footage
  (`campus_gpu`, the six classroom and corridor cameras recorded 17 September, 09:30 to 10:30).
- The three-tier cascade, the evidence board, guardrails, replay from the hash-chained log, the
  activity log, alerts (web and Firebase push), and the full web app (five areas, six roles) all
  run on the real campus site, not only the public demo sites.
- The annotation pipeline (Event Records, proposers, rule and model judges, a human review queue,
  dataset releases) runs end to end and has been scored, for the first time, against real campus
  ground truth (two 30-second clips, see the results slide).

### Slide: measured, partly measured, pending (use your own 15 December Part 2 table)

Your own checklist already has this exact slide built: "Of 31 claims made in the proposal, SRS and
deck, 1 is fully tested, 12 are partly tested, 13 are not tested, and 5 have changed since the
proposal and must be stated as changed." Use that table directly; it is more honest and more
specific than anything written fresh tonight could be. The one update worth making to it before
the defence: claim 15 ("wrong ids, splits and merges across cameras and days") should note that
campus_gpu has no site calibration yet, which is the concrete reason campus cross-camera identity
accuracy still has no number, not just "needs global IDs" as currently phrased.

---

## B. SDS section 2: Changes since the proposal defence (draft content)

### 2.1 Platform and agent

The proposal described an external, hosted reasoning model reading text extracted from footage,
with no face recognition anywhere in the system. Both changed by team decision before this
defence. The agent is now a local reasoning model (Qwen3 family) served from the lab GPU
workstation through an OpenAI-compatible interface, with a separate vision model (Qwen3-VL-2B)
on the same lab network as its only way to look at an image. A hosted API client exists in the
code as an optional, off-by-default experiment for public data only; `check_egress` in
`parallax/orchestrator/llm.py` refuses every model host outside the lab network whenever a site
declares `data_class: campus`, which is the default for a new site file. Face recognition was
added as one identity channel of Module 2, fused with appearance and gait rather than used on its
own, with every identity kept pseudonymous throughout the platform; a mapping from a pseudonymous
id to a real name, where one exists at all, is kept on the lab machine and never leaves it.

### 2.2 Modules

Module 2's gait channel (SkeletonGait) carries a research-only licence tag, so it is reported as
an ablation in the research build and is refused outright by the product build; this did not
change what Module 2 does on campus footage today, since appearance and the new face channel
already carry the production verdicts, but it changes what can be claimed about gait as a shipped
capability. The clothing-change weakness found during Module 2 evaluation (appearance rank-1 of
3.5 to 6.0 percent across a change of outfit, measured on MEVID) is reported as an open problem in
this document rather than left out of it; it is the direct, measured reason the production
appearance bundle and the clothing-change bundle are shown side by side rather than merging into
one number.

### 2.3 Data, annotation and evaluation

The proposal's two-institution dataset is not abandoned, the sequencing changed: the second
institution's footage is collected and will be labelled, after this defence, with the same
semi-automatic and automatic annotation pipeline already built for SEECS, so that the system
trained and calibrated on SEECS ground truth can be evaluated on it as a genuinely held-out
generalisation test, which is a stronger test of RQ2 than labelling both sites the same way up
front would have been. Manual ground truth on the real campus footage currently covers two
30-second clips (D001 and D006, about 46 and 45 people respectively), with identities recorded
locally within each clip; cross-clip and cross-day identity linking exists as a model-assisted
shortlist awaiting human review, not yet as a scored result, so any claim about re-identification
accuracy on real campus footage should be stated as pending, separate from the public-data
re-identification numbers already measured.

---

## C. SRS additions

### 4.3 Module 2 (M2), requirement addition for the face channel

Suggested new or amended requirement text (give it its own `FR-M2-n` id in the existing numbering,
do not renumber the ones already there):

> The system shall treat face recognition as one identity channel among appearance and gait,
> fused by the reliability routing already defined for Module 2, never the sole basis for a
> known verdict. Every identity exposed through the platform, in the web app, the event log, the
> activity log and every API response, shall use a pseudonymous identifier. A mapping from a
> pseudonymous identifier to a real name, where the platform holds one, shall be stored and
> accessible only on the lab workstation, never through any API route or exported report.

### 4.12 Scene normality with V-JEPA (JP), status note

Add a one-line status note directly under the section heading, not buried in a requirements table:

> As of 17 December 2026, this feature is designed and its extraction script is written and
> unit-tested against the real campus footage inventory; no normality scores have been produced
> yet. Every requirement under this heading describes intended behaviour, not a measured one.

### 5.3 Security and privacy requirements, confirm these two exist with their own ids

> `NFR-SEC-n`: On a site whose configuration declares `data_class: campus` (the default for a new
> site), the agent shall refuse to send a request to any language or vision model host outside the
> lab network, checked in code before the request is made, not only by configuration.
>
> `NFR-SEC-n`: A push notification sent from a site whose configuration declares `data_class:
> campus` shall contain only a fixed message text and the alert id. It shall not contain the alert
> kind, severity, camera, location, subject or any image.

### 7.2 Requirements traceability summary

This section is the one the rubric image is actually asking about, and it is close to empty right
now relative to the 96 requirement ids the SRS already defines in sections 4 and 5. Build it as a
table with one row per `FR-*` or `NFR-*` id, the suite or test file that exercises it, and its
current status (tested, partly tested, not tested, changed since proposal), reusing the exact
wording from your Part 2 claims table where a requirement maps onto one of those 31 claims. This
is the same artifact as the requirement-to-test coverage matrix discussed for the test plan; build
it once and use it in both documents rather than writing it twice.

---

## D. Objectives and research questions: do they need rephrasing

Short answer: the three research questions do not need to change. RQ1 (does the integrated agentic
pipeline improve on manual monitoring), RQ2 (the Western-to-Pakistani gap and what local
fine-tuning closes), and RQ3 (evidence-grounded, replayable, abstaining verdicts) all still
describe exactly the system you have built; nothing about adding a face channel, moving the agent
local, or deferring the second institution's labelling changes what question any of the three asks.

What is worth tightening is the **objectives and success criteria** under them, in two places:

1. Wherever an objective still implies "no face recognition" or "external reasoning model" as a
   design constraint rather than a description, update it to match section 2 above, since an
   objective that contradicts the design section it sits beside is the kind of inconsistency a
   committee catches quickly.
2. Wherever a success criterion names a number that has since been measured (fall detection AUC
   0.928, Market-1501 rank-1 0.940, the 7.6 percent wrong-id rate at 46.8 percent abstention on 79
   held-out pairs), state the measured number next to the target, so the slide reads as progress
   against a target rather than a bare target with no result beside it.

Do not add a fourth research question for the face channel, V-JEPA, or the annotation pipeline's
own evaluation; each of those is already a sub-claim inside Module 2 (RQ2, RQ3) or Objective 1
(the annotation pipeline), and a new RQ this close to the defence would need its own success
criteria and measurement, which is exactly the kind of scope growth your own 15 December checklist
is already trying to hold the line against.
