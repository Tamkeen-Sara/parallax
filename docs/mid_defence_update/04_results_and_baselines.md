# Results, by module and component: baselines, hypothesis tests, and what is still pending

Every number here is taken directly from a file in `results/` or from `worklog.md`, with its
source named. Per the naming trap noted in file 02, the site id is given next to every number so
"campus" never silently means three different things. Nothing here is a scripted-planner number, a
synthetic-footage number, or a stand-in-model number presented as a real result (CLAUDE.md rule
6); where a number comes from a stand-in component, it is marked as such.

## 1. Module 1: anomaly detection (fall, scene behaviour)

| Measure | Value | Site / data | Source |
|---|---|---|---|
| Fall classifier, window AUC | 0.928 | Le2i, held-out rooms (public) | 15 Dec checklist, part 1 item 6 |
| Fall classifier, precision at the chosen threshold | 1.0 | Le2i, held-out rooms (public) | same |
| False fall flags per camera hour | 1.8 to 101 depending on the room | Le2i (public) | same |
| Attribute VAD, authors' own code | 0.933 | CUHK Avenue (public) | same |
| Attribute VAD, this project's open-licence reimplementation | 0.786 (reported as failing the gate) | CUHK Avenue (public) | same, `configs/suites/anomaly_vad_avenue*` |
| Cascade alert rate | 0.41 alerts per camera hour | `meva_a` (public, MEVA) | same |

Not yet measured: false alarms per camera hour on real SEECS footage; the known-harm head
(VadCLIP-style on UCF-Crime) is not built; open-set discovery (`unknown_cluster`) is built but never
evaluated; local fine-tuning gain on campus data (RQ2) has not started, since it is gated on a
frozen ground truth release.

## 2. Module 2: long-term re-identification

### Public-data training baselines (the real, measured gap this project reports for RQ2)

| Measure | Value | Data | Source |
|---|---|---|---|
| Production appearance bundle (2026.11.10-181557), Market-1501 rank-1 | 0.940 | Market-1501 (public) | 15 Dec checklist |
| Production bundle, Market-1501 mAP | 0.874 | Market-1501 (public) | same |
| Production bundle on Celeb-reID (clothing change), rank-1 | 0.52 (fails the gate) | Celeb-reID (public) | same |
| Production bundle on Celeb-reID, mAP | 0.08 | Celeb-reID (public) | same, confirmed as a real model score, not a bug, in commit `8f780f5` |
| Clothing-change bundle (2026.10.07-061608), Celeb-reID rank-1 | 0.66 | Celeb-reID (public) | 15 Dec checklist |
| Clothing-change bundle, Celeb-reID mAP | 0.28 | Celeb-reID (public) | same |
| MEVID, clothing-change bundle | 61.4, versus the CAL baseline's 52.5 | MEVID (public) | same |
| MEVID, clothing-change weakness | rank-1 3.5 to 6.0 percent across a change of outfit | MEVID (public) | same |
| Face channel (YuNet detector, SFace embedder), LFW accuracy | 0.995 | LFW (public) | same |
| Face channel's effect on merged identities | 25.9 percent down to 2.3 percent | CHIRLA (public) | same |

The Celeb-reID gate failure beside the clothing-change bundle's pass is the project's own honest
trade-off evidence for RQ2: a model tuned for surveillance re-identification (short time windows,
same outfit) is not the same model as one tuned for long-term, clothing-change identification, and
reporting both side by side, as a team decision made on 16 December, is more informative than
picking whichever number looks better.

### CHIRLA office footage (`module2_campus.json`; despite its file name this is CHIRLA, public
data, cameras cam01 to cam03, not SEECS campus footage)

An ablation ladder, each row adding one change, thresholds calibrated on day 1 only:

| Change | IDF1 | Wrong id rate | Cross-day consistency | Live accuracy |
|---|---|---|---|---|
| Histogram stand-in embedder (pre-training baseline) | 0.18 | n/a | n/a | n/a |
| Trained appearance model (Market-1501) | 0.206 | 0.427 | 0.0 | 0.16 |
| + overlapping camera groups | 0.278 | 0.405 | 0.25 | 0.157 |
| + day-1 replay calibration | 0.493 | 0.349 | 0.111 | 0.383 |
| + offline consolidation every 5 minutes | 0.625 | 0.365 | 0.2 | 0.424 |

Model comparison on the same footage, consolidation on:

| Model | IDF1 | Wrong id rate | Cross-day consistency | Live accuracy |
|---|---|---|---|---|
| Market-1501 only (2026.10.06-060501) | 0.514 | 0.45 | 0.1 | 0.329 |
| Market-1501 + CHIRLA office crops (2026.10.07-182420), the one now used | 0.608 | 0.364 | 0.333 | 0.449 |

### Site A (`meva_a`, public MEVA) threshold retraining

| Measure | Value | Source |
|---|---|---|
| Wrong id rate after refitted thresholds | 7.6 percent | `results/p4_retraining_loop_meva_a.json`, 15 Dec checklist |
| Abstention rate at that threshold | 46.8 percent | same |
| Held-out pairs checked | 79 | same |

### Real SEECS campus footage (`campus_gpu`): what exists and what does not

- The six-camera perception cache for 17 September, 09:30 to 10:30, is built and the site serves
  from it; this is the first time the live pipeline has actually run against real SEECS footage.
- Module 2 identity accuracy on `campus_gpu` has **no number yet**, for a stated, concrete reason:
  the site has never been calibrated (every tracklet's `gt_identity` field is empty), so it runs on
  CHIRLA's generic thresholds, not thresholds tuned to this site. A visible symptom of this
  (same-moment "jumps" between non-adjacent rooms, and one identity mixing two visibly different
  people) was found and given a conservative, explicitly-labelled stopgap today, not a fix
  (`worklog.md`, "15:05" entry). Report this on the claims slide as "not yet measured, cause
  identified", not as a silent gap.
- Global identity linking across the two ground truth clips (D001, D006) exists only as a
  model-assisted, unreviewed shortlist (top 15 whole-matrix candidate pairs, similarity scores
  reported, no ground truth to score against). State this as a candidate list, never as an
  identity-linking accuracy result.

## 3. Module 3: person search and reports

| Measure | Value | Data | Source |
|---|---|---|---|
| Text matcher, recall at 1 | 0.576 | RSTPReid (public) | 15 Dec checklist |
| Text matcher, recall at 10 | 0.887 | RSTPReid (public) | same |
| Attributes, mean accuracy | 0.794 | PA-100K (public) | same |
| Attributes, macro F1 | 0.641 | PA-100K (public) | same |
| Photo search, rank-1 | 0.849 | CHIRLA (public) | same |

Not yet measured: a local clothing vocabulary against real campus descriptions; the share of
report statements actually supported by stored records (the claim-checking code exists, the
measurement on a sample of reports does not).

## 4. Ground truth pilot: pipeline against manual boxes, D001 and D006 (first real campus-footage scoring)

Source: `results/gt_pilot_d001_d006.json`, RF-DETR plus ByteTrack with the campus site settings,
scored against the two dense ground truth clips, 16 December 2026.

- Pooled detection precision: **0.8204**. Pooled detection recall: **0.6023**.
- Recall splits by coverage level (how much of a person's identifying features are visible, the
  same axis the concealing-attire evaluation uses, see file 05): the "open" group (72 people,
  nothing concealed) and the "partial" group (18 people) both score above the pooled recall; the
  "full" group (1 person) is marked insufficient because one person is not enough to report a rate
  from. This split is one of the few places the concealing-attire question already has a real,
  if small, campus-footage number behind it, not only the public-data proxy.
- Attribute agreement against the vision-model proposals: Backpack and HandBag agree well (0.988,
  0.941), but both compare against a sample where almost nobody actually carried one (model false
  positives are the only disagreement, agreement is high mostly because the true rate is near
  zero, not because the small positive class was caught). LongCoat agrees at 0.928 on a similarly
  small positive sample (1 of 83 annotated yes). Upper body colour, the one attribute with a
  real spread of values rather than a rare yes/no, agrees only 0.3247, which is the honest,
  already-known weak point, not a number to improve by re-sampling.
- Caveat to state out loud at the defence: several of these attribute agreement numbers are
  computed on only 1 to 4 true positive cases. Report them as a pilot on a sample too small for a
  confidence interval, not as a validated accuracy figure, which is exactly how your own 15
  December checklist already frames this work ("reported as a pilot").

## 5. Reasoning agent (RQ3)

### Site A (`meva_a`, public MEVA), local Qwen3-8B, two independent Kaggle runs

Source: `results/agent_meva_a.json`, run 1 (`tamkeensara/site-replay-meva-a-agent`, commit
`42569b0`) and run 2 (`sanakhitran/site-replay-meva-a-agent`, commit `d9c2cf5`), both Qwen3-8B on
vLLM 0.8.5, full site A replay (145 recordings, 12 cameras).

| Measure | Run 1 | Run 2 |
|---|---|---|
| Agent cases decided by the local model | 10 of 10 | 10 of 10 |
| Verdicts | 5 abnormal, 5 insufficient | 5 abnormal, 5 insufficient |
| Abstention rate | 0.5 | 0.5 |
| Evidential soundness, after the guardrail | 1.0 | 1.0 |
| Soundness before the guardrail (what the model wrote unfiltered) | 0.818 (9 of 11) | 0.846 (11 of 13) |
| Verdicts changed by the guardrail | 1 | 1 |
| **Cases replayed exactly from the log** | **10 of 10** | **10 of 10** |
| Same verdict as run 1, same event | not applicable | 10 of 10 |

This is worth stating plainly to your supervisor: your own 15 December checklist and the open
items note both still say site A replay was "2 of 4 after a log break." The current
`results/agent_meva_a.json`, from a run after that, shows 10 of 10 on two independent Kaggle
accounts. Read this as a defect that has since been fixed (likely by the rerun guard added in
commit `60d12ac`, which restores a case rather than letting a timed-out scripted-planner fallback
overwrite it), not as a claim to re-verify from scratch tonight. Say "replay was broken, the rerun
guard fixed it, both current runs show 10 of 10" rather than leaving the old 2-of-4 number
standing uncorrected.

### Public demo site literally named `campus` (CHIRLA office plus CUHK Avenue, not real SEECS
footage)

Source: `results/agent_campus.json`. 20,617 frames across 5 cameras, 94.4 ms mean latency, 7
Tier 1 flags, 5 confirmed at Tier 2, 5 alerts, 9 agent cases, evidential soundness 1.0, 9 of 9
cases replayed exactly, event log chain valid over 1,460 records.

### Real SEECS campus footage: no agent case numbers yet

The 32-case agent suite (`configs/agent_suite/`) is built and committed but has not run; it needs
the lab GPU with Qwen3-8B, which is currently occupied by the six-camera perception cache build.
No agent verdicts on real campus events exist yet. State this as open on the claims slide, not as
partly measured.

## 6. Scene normality with V-JEPA 2 (new since the proposal)

`scripts/jepa/vjepa_campus.py` is written and passes its unit test against the real 6,054-clip
campus footage inventory. No `results/*jepa*` file exists. There are no normality scores, no
per-camera plots, and no held-out-room gap number to report tonight. This is the one item on the
whole plan most likely to still be open at the defence itself; say so directly rather than
implying a run is in progress if it is not actually running.

## 7. UG corridor occupancy (real SEECS campus footage, counts only, no identity)

Source: `worklog.md`, "13:10" entry, `scripts/ug_occupancy_report.py`. Full 17 September day, one
corridor camera: 6,749 frames, 10,223 person boxes, 5,051-second run, busiest minute bucket 204
people. Detection and tracking only, no appearance or pose model, explicitly a headcount, not a
re-identification result; it is not wired into the Grafana dashboards, which only track platform
metrics, not one-off reports.
