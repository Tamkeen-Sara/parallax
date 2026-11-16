# Parallax: research audit and paper feasibility (literature to 10 November 2026)

Method. Five literature reviews (P1 annotation, P2 and P4 benchmarks and transfer, P3 agent, P5 re-identification, and a sweep for new opportunities), each from live search, then a read-only look at the project folder (code, configs, docs and the saved results files). Absence claims ("found no paper") come from limited searches of roughly 40 to 80 queries per review, not systematic reviews, and are marked unverified. Venue dates are marked verified only when read from an official page. Where a date came from an aggregator it is labelled as such.

Limits of this audit. The P3 review was delivered earlier in this session and I did not re-verify its details here, so the P3 section leans on the project's own earlier agent literature notes plus the new sweep. Several arXiv and PMC pages were blocked, so some figures come from search snippets. Do not cite a number below in a paper before opening the primary source.

## 1. Short answer

| Paper | Novelty | Can it be done by May 2027? | Verdict |
|---|---|---|---|
| P1 annotation hours versus agreement, with seeded errors | Partially novel | Yes, as a pilot, on public data | Pursue, reposition |
| P2 two-site benchmark with local-vocabulary search | Partially novel, venue problem | Only in a reduced form | Merge with P4 |
| P3 evidence-grounded verdicts, abstention, replay | Narrow but defensible | Yes, if the local Qwen3 run happens | Pursue, narrow |
| P4 cross-site gap and transfer | Partially novel, the strongest | Yes on public data plus a campus slice, fully only if the second site is recorded | Pursue, lead paper |
| P5 abstention-aware long-term re-ID with gait ablation | Incremental as a bundle | Reframe first | Reframe as gallery integrity, fold into P4 or post-defence |

Nothing is impossible, but two framings must change (P1 and P5), one must be merged (P2 with P4), and one new topic deserves a slot (scene normality profiles plus the no-labels evaluation protocol). The binding plan of 28 October names P1, P3 and P2 as the three submissions before May. The evidence below argues for P1, P3 and a merged P2 and P4 instead. That is a proposal for the team and supervisor, not a change.

## 2. Where the project actually stands (from the folder)

Evidence read from `results/*.json`, configs, docs and the frontend. Nothing was run.

- Module 2 on CHIRLA, three days: IDF1 0.625, wrong-id rate 0.365, cross-day accuracy 0.20, live accuracy 0.42. The best appearance model (Market-1501 plus CHIRLA office crops) gives IDF1 0.608 and cross-day AUC 0.819. These are real-model numbers on public data. The appearance and gait components in the live pipeline are still stand-ins unless a bundle is promoted.
- Module 1 fall detection on Le2i Home: window AUC 0.928, video recall 0.649, precision 1.0. Public data only, small and staged.
- Module 3 on RSTPReid: rank-1 0.482, rank-10 0.845, English only. No local-vocabulary work yet.
- Agent run: 9 cases, evidential soundness 1.0, 9 of 9 replayed, hash chain valid over 1,460 records. This ran on a public site with a hosted model (Groq), which the project treats as an optional experiment. It is not the local Qwen3 agent, and nine cases is too few to report as a result.
- Annotation engine: on a simulated identity-pair review over CHIRLA, the judge false-accept rate was 0.476 against a threshold of 0.02, so auto-accept is refused. The simulated review is not human data. No human annotation study has been run.
- Campus footage: a read-only footage index and a site file for ten cameras (F01 to F10, 17 to 30 September 2026) exist. No campus labels, no second-site footage, and no staged events are present in the folder. The plan needs about 169 person-weeks (about 137 with AI-assisted coding) against 54 to 63 available.
- Engineering is ahead of evidence. The spine, four pipelines, guardrails, replay, API and web app are built and tested (45 test files). The gaps are measurements: human data, local-agent runs, campus labels, second-site data, ethics approvals.

Reading of the state. The platform is strong enough to support papers. The papers are limited by data and human studies, not by code. That is good news for scope, because the missing pieces are mostly protocol, ethics and annotation work, which can be started now.

## 3. Paper by paper

### P1: Annotation hours saved versus quality retained (with seeded wrong proposals)

Closest prior work.
- Gutierrez et al. (arXiv 2510.21798): counterbalanced pre-annotation study on surveillance-type video, 18 volunteers, 180 sessions, mean time down 23.1 percent. Agreement was measured with mutual-information scores, the consensus included assisted annotators, and no seeded errors were used.
- Shen et al. (arXiv 2609.27327, a CHI 2027 submission preprint): human verification of model output cut video annotation time by 48.9 percent across 15 tasks. I did not find a seeded-error design in the portion I read.
- MAVEN (arXiv 2605.21917): agentic pipeline that reports neither annotation time, agreement, nor automation-bias results. Do not confuse it with arXiv 2608.18096.
- Methodology templates outside video: Beck et al. (arXiv 2509.08514, 2,784 crowdworkers, preregistered, wrong pre-annotations; conceptual errors caught about 31 percent of the time versus about 82 percent for spelling errors), Ashktorab et al. (arXiv 2409.08937), Buçinca et al. (arXiv 2102.09692), Schroeder et al. (ACL Findings 2025).

What is already done: assisted versus unassisted time savings on video, and the finding that wrong suggestions lower quality in non-video tasks. What looks open (unverified absence): seeded wrong proposals in a video or identity-pair task with catch rate reported beside time saved, a hidden gold audit independent of all annotators, and whether a judge model's "verified" flag increases uncritical acceptance.

Verdict. Pursue, but change the headline. Lead with the safety side: seeded-error catch rate and accuracy against independent gold, plotted against hours saved. Report agreement only as a secondary outcome, because shared proposals can raise agreement while raising shared error. Treat the judge flag as an experimental factor.

What it needs.
- Participants: 2 to 4 annotators supports a pilot, not population claims. Use items as the unit of inference, a cluster bootstrap over items, and a simulation-based power analysis. Plan 40 or more seeded items per task type, with a realistic seeded fraction (about 10 to 20 percent) rather than Beck's stress-test rate.
- Design: Latin square with disjoint matched item sets, preregistration on OSF before collection, time measured from logs with idle gaps excluded.
- Gold: CHIRLA labels were produced semi-automatically, so re-adjudicate the hidden audit set manually with two independent adjudicators who never see proposals.
- Scope: public data only for the first paper (CHIRLA and Avenue, check their licences), identity pairs and event clips, no campus footage.
- Ethics: annotators are human participants, so confirm the university process.
- Risks: scoop by the Gutierrez group or by Shen et al., underpowered claims, and the current judge false-accept of 0.476 which means the engine is not yet a good proposer or judge on its own.

Likely venues. A CVPR 2027 data-centric workshop (paper deadlines not yet published, a February to March 2027 date is my inference from the 2026 precedent), a CHI 2027 poster (due 21 January 2027, confirm that this is the right track), or HCOMP 2027 (no call found).

### P2: Two-site benchmark and protocol, with local-vocabulary search

Closest prior work. NWPU Campus (scene-dependent anomalies, public, no re-ID), ARIC (classroom images released as derived features instead of pixels), IUST_PersonReId (1,847 identities, five sites, faces blurred, no stated consent process), CHIRLA (22 people, consented, CC-BY academic use), MEVID (staged, IRB approved), VReID-XFD (Kaggle evaluation server, public data). Local-vocabulary search: Bi-IRRA is multilingual but covers English, Chinese, French and German, COCO-Urdu has Urdu captions with no retrieval results, and I found no Urdu, Hindi, Arabic or code-mixed person-search benchmark with garment terms such as shalwar kameez, dupatta or abaya. That last claim is an unverified absence, so run one more targeted search before asserting it.

The venue problem. NeurIPS 2026 Evaluations and Datasets requires data to be accessible to reviewers and public by camera-ready, and says gated access is only for exceptional cases like medical data and that a data transfer agreement is not an acceptable shield. ACM MM 2026's dataset track requires a dataset link at submission. A benchmark whose footage is not releasable will not pass these as written. I found no peer-reviewed re-ID or anomaly benchmark that lives only behind evaluation by submission, so that route is a risk, not a precedent. IEEE T-BIOM is the best fit: it expects data to be available but allows a justified exception, and it requires IRB details and consent-to-publication wording.

Verdict. Novel in combination (South Asian campus, two institutions, cross-day re-ID, events, local vocabulary), but not publishable as a pure dataset paper under the current no-release rule. Merge it into P4 as the protocol and data section, release a small consented or staged public subset plus derived features (keypoints, shallow embeddings) and code, and keep the rest as a private hold-out.

What it needs. Frozen splits and protocol before labelling, a datasheet and annotation guidelines, inter-annotator agreement, a baseline suite (CLIP-ReID, SOLIDER, a SigLIP 2 zero-shot baseline, a single-scene anomaly baseline), ethics and consent details, and at least 100 to 200 test identities if possible (my judgement, not a published threshold). Current state: M3 is English only (RSTPReid rank-1 0.482), there is no campus label set, and the vocabulary work has not started.

### P3: Evidence-grounded verdicts, abstention and forensic replay

Landscape. Agentic anomaly detection is crowded: PANDA (NeurIPS 2025), GST and VTO from the project's earlier notes, plus the 2026 cascade and small-model papers (Cerberus, QVAD, VIBES, MemoVAD). Explainability work grounds claims in objects but does not test abstention or replay (Instance-Aligned Captions, arXiv 2601.08155; this was judged with an LLM and had no human study).

Verdict. A broad "agentic surveillance" claim is behind the frontier. The defensible claim is narrow: verdicts whose every sentence cites verified evidence, that abstain when evidence is insufficient, and that replay exactly from a hash-chained log. Frame cost and latency figures as a results section, not a contribution: published numbers already exist on GPUs, and I found no CPU-only cascade result, which is useful but thin.

What it needs. This is the biggest evidence gap in the folder. The only agent run is nine cases with a hosted model on a public site. It needs the local Qwen3 agent, a larger case suite, an ungrounded-agent baseline, a measure of evidential soundness against human judgement, the effect of abstention on error, and a replay test. The scripted planner must never be reported as agent results.

### P4: Cross-site gap and transfer

Evidence the gap is real but not cleanly measured.
- Re-ID cross-dataset collapse: a study (arXiv 2212.09981) reports MGN at 0.22 mAP trained on Market-1501 and tested on CUHK03, against 0.76 in-domain, with no fine-tuning.
- Modest attire: on IUST, CLIP-ReID reaches 51.6 mAP against 89.67 on Market-1501, and trained on Market and tested on IUST gives only 5.01 to 6.69 mAP. Female mAP was 36.27 against 62.21 for male, with a gender-imbalanced training set. This is the only attire-fairness result I found.
- Anomaly detection: a 2026 position paper (arXiv 2605.12725) argues the field is misframed, that location-dependent normality is ignored, and that cross-scene protocols are missing, but its numbers are mixed-protocol and illustrative by its own account.
- Text-based person search: I found no cross-institution or cross-country study.

Verdict. The strongest paper. The open piece is a controlled, same-method measurement of within-scene, cross-scene and cross-institution gaps, plus how much local fine-tuning recovers, with site-disjoint and day-disjoint splits. It can run largely on public data (Market-1501, MSMT17, CHIRLA, MEVID, IUST as a modest-attire proxy) plus a campus slice. A full cross-institution result needs the second site.

What it needs. A campus slice large enough for confidence intervals (bootstrap over identities), per-site and per-gender or attire subgroups reported with care, ethics approval for any attire-stratified reporting, and the second-site recording, which likely involves minors and is the hardest approval on the critical path. Without the second site, state clearly that the second point is a public proxy (IUST), not a second institution.

Likely venues. CVPR 2027 main (submission 16 November) is out of reach. IJCB 2027 (13 to 17 September 2027; full paper date of 9 April 2027 per an aggregator, confirm on the IEEE Biometrics Council page) is the realistic target, with T-BIOM as the journal option. ICCV 2027 dates are unverified (one aggregator projects early March 2027).

### P5: Abstention-aware long-term open-set re-identification, gait as an ablation

Landscape.
- Clothes-changing re-ID is incremental (ICCV 2025 CSCI; MSP-REID 2026). Lifelong clothes-changing re-ID is now a named setting at ICML 2026 but closed-set and evaluated only on LTCC and PRCC.
- MEVID is hard: the original best method reached 52.5 rank-1 and 27.1 mAP overall, and about 5 percent on different clothes.
- Open-set rejection is a face-biometrics literature (rank-consistency methods, arXiv 2508.06357 and 2607.12903). In whole-body BRIAR results (FarSight, arXiv 2505.04616), gait was the weakest open-set channel (FNIR 75.9 percent at 1 percent FPIR) while the fused system reached 44.9 percent.
- Skeleton gait is weak: on Gait3D SkeletonGait reaches 38.1 rank-1 against 74.4 for a silhouette model, and it depends on pose quality. COCO-17 keypoints from wide CCTV are the hard case. SkeletonGait is also research-licence only.
- A foundation-model comparison (arXiv 2601.20598) reports zero-shot SigLIP2 holding up better in the wild than DINOv2, while fine-tuned CLIP-ReID wins in-domain. The text and tables disagree in places, so use the numbers as indicative.
- Memory contamination analogies exist in industrial anomaly detection (arXiv 2608.22082, 2608.23295, 2608.17775): a tiny share of bad memory entries causes a sharp drop, filtering has a cost, and perfect simulated feedback is an upper bound. None is re-ID.
- A 2026 title ("Memory-Driven Person ReID for Identity Consistency in Multi-Object Tracking") looks like close prior art and could not be opened. Read it before writing anything about consolidation.

Verdict. As a bundle (CLIP-ReID plus thresholds plus bookkeeping) it is incremental. Gait should be reported as a conditional or negative result. The better claim is gallery integrity: how auto-enrolled provisional identities, merges and wrong operator corrections contaminate a persistent gallery, and whether abstention, purity checks, trust weights and consolidation reduce splits, merges and wrong ids across days. A second testable claim is whether confidence-gated abstention degrades under day-to-day and clothing drift (a theory paper, arXiv 2603.09947, predicts it should). I found no direct re-ID study of either.

What it needs. Ablations of your own pipeline on CHIRLA (no consolidation, no abstention, no routing), because there is no published CHIRLA comparator for the 0.625 IDF1. MEVID baselines (CAL, and VCLIP once its numbers are retrieved), FNIR at fixed FPIR, per-attire reporting with sign-off, and the real appearance bundle promoted so the results are not from the histogram stand-in. CHIRLA has only 22 identities, which limits power.

Recommendation. Do not run P5 as a standalone paper before May. Fold the gallery-integrity ablations into P4 as a section and target T-BIOM or IJCB, or keep it post-defence.

## 4. Other possibilities found

1. Scene-normality profiles plus a no-labels evaluation protocol (best new idea). Per-camera normality as a readable, versioned, operator-editable artifact with edit provenance, evaluated by operator-reviewed unusual events at a fixed alert budget, audit samples and staged events, with cross-site transfer. Closest work: Cerberus (rules, concept drift as a stated limit), VIBES (online per-scene normality on expressway video), MemoVAD (anomaly prototypes only), ALFred (operator thresholds). I found nothing applying hash-chained edit history to a normality profile (unverified). Pairs naturally with T6 and T8 in the task plan. Treat the cascade cost table and open-set clustering as sections of this paper, not separate papers.
2. Timetable versus observed use. Infer whether a room is in a scheduled session, scheduled but empty, or unscheduled but occupied, and measure how often a real timetable is wrong. I found no paper doing this (unverified). It is a short workshop paper, and it depends on PR2.
3. Operator interface study. A within-subject study of decision time, accuracy and over-reliance with and without evidence and verdict chips. I found no controlled comparison of boxes, masks and skeletons for operator performance (unverified). Needs 12 to 20 participants and ethics approval. Candidate venues: HCI and human-AI venues after the console is stable (IUI 2027 and FAccT 2027 deadlines have passed).
4. Cost of privacy filters on small VLMs. An existing result (arXiv 2510.23190) covers 4B to 8B models only. A 2B model on indoor footage is a small, cheap experiment, best as a section.
5. Footage clock offsets. A short technical note on estimating per-camera clock offset from content. Shallow search, unverified.
6. Drop role inference as a paper. Behavioural role estimation reads as biometric categorisation of people by group, needs labels on real people and is hard to publish. If role-like context is needed, count people present during a scheduled session. Separately, the project's earlier note that the EU AI Act ban on inferring emotions in education applies from August 2026 is wrong: the audit found it has applied since February 2025. A report that high-risk obligations were deferred to 2 December 2027 is unverified, and whether surveillance falls under Annex III was not verified. Pakistan is not subject to the Act, but EU and US reviewers will use that lens.

## 5. Venue calendar (as of 10 November 2026)

| Venue | Date | Status |
|---|---|---|
| CVPR 2027 main | Registration 10 Nov, submission 16 Nov 2026 | Verified. Out of reach for new work. |
| CVPR 2027 workshops | 20 to 21 June 2027. Accepted workshops announced about 22 to 23 December 2026 (sources differ) | Verified. Workshop paper deadlines not published. February to March 2027 is an inference. |
| IJCB 2027 | Conference 13 to 17 Sept 2027. Full paper 9 Apr 2027 | Date from an aggregator, confirm officially. Best fit for P4 and P5. |
| IEEE T-BIOM | Rolling | Verified. Special issues exist, deadlines not retrieved. |
| CHI 2027 | Posters due 21 Jan 2027, conference 10 to 14 May 2027 | Verified for posters. Confirm the right track. |
| ICCV 2027 | Conference October 2027, deadlines unclear | Unverified. Aggregator projects early March 2027. |
| ACL 2027 | ARR deadline 4 Jan 2027 | Verified. Weak fit. |
| HCOMP 2027 | No call found | Unverified. Best thematic fit for P1. |
| Information (MDPI) special issue | 31 May 2027 | Verified, low prestige, deadlines often extended. |
| WACV 2027, WACV 2027 RWS workshop, FG 2027, IUI 2027, FAccT 2027 | Passed (August to November 2026) | Closed. |
| NeurIPS 2027 E and D | Not announced | Poor fit for non-public data. |

## 6. Recommended portfolio (proposal, to discuss)

Before the May 2027 defence:
1. P1 pilot (public data, human study, preregistered). Start ethics for participants and the annotator recruitment now. Target a CVPR 2027 data-centric workshop or a CHI poster.
2. Merged P2 and P4: two-site protocol, cross-site gap, local-vocabulary search, gallery-integrity section, public subset plus derived features. Target IJCB 2027 (9 April, confirm) or T-BIOM. If the second site is not recorded by about February, submit the public-proxy version and say so.
3. P3 narrowed to evidence, abstention and replay, after the local Qwen3 run. Target a workshop, or a journal after the defence.

After the defence: scene-normality profiles paper with the no-labels protocol, timetable versus observed use, the operator study.

Why this differs from the plan. The plan's P2 is blocked by venue rules unless merged and given a public part, P4 is the strongest claim and is only a side note there, and P5 is incremental unless reframed. This does not need new capacity. It reuses the same data and protocol work under fewer papers.

## 7. Actions that unblock everything (in order)

1. Start the ethics amendment: participant study for P1, staged events at SEECS, and the second-site recording (minors). This is the critical path.
2. Run the local Qwen3 agent on a larger case suite and record the results (P3).
3. Promote a real appearance bundle, then rerun the CHIRLA ablations (P4, P5).
4. Label schema v0.2 and a pilot agreement check (task T5).
5. Freeze the evaluation protocol and splits before labelling any campus data.
6. Read the primary sources for every number above that came from a snippet or secondary summary, and open the "Memory-Driven Person ReID" paper.
7. Confirm IJCB 2027, ICCV 2027 and CVPR 2027 workshop deadlines on official pages in January.

## 8. Open questions for the team

- Timetable format, and whether it covers both sites.
- The written campus rule and the break times.
- Whether cleaners and guards wear uniforms (this affects whether any role context is needed at all).
- Whether the second site actually involves minors, which changes the ethics path for P2, P4 and the operator study.
- Whether the supervisor will accept swapping P2 for a merged P2 and P4.

## Sources (main ones)

- [Is video anomaly detection misframed? (arXiv 2605.12725)](https://arxiv.org/pdf/2605.12725)
- [Cerberus (arXiv 2510.16290)](https://arxiv.org/html/2510.16290v1)
- [Gutierrez et al., pre-annotation study (arXiv 2510.21798)](https://arxiv.org/abs/2510.21798)
- [Shen et al., verification of model output (arXiv 2609.27327)](https://arxiv.org/html/2609.27327v1)
- [Beck et al., seeded errors and annotators (arXiv 2509.08514)](https://arxiv.org/html/2509.08514v1)
- [MAVEN (arXiv 2605.21917)](https://arxiv.org/pdf/2605.21917)
- [IUST_PersonReId (arXiv 2412.18874)](https://arxiv.org/html/2412.18874v2)
- [CHIRLA (arXiv 2502.06681)](https://arxiv.org/html/2502.06681v2)
- [MEVID (arXiv 2211.04656)](https://arxiv.org/pdf/2211.04656)
- [ARIC (arXiv 2410.12337)](https://arxiv.org/html/2410.12337v2)
- [Cross-dataset re-ID gap (arXiv 2212.09981)](https://arxiv.org/pdf/2212.09981)
- [Person re-ID in 2025 (arXiv 2601.20598)](https://arxiv.org/html/2601.20598)
- [OpenGait benchmark study (arXiv 2405.09138)](https://arxiv.org/pdf/2405.09138v2)
- [FarSight on BRIAR (arXiv 2505.04616)](https://arxiv.org/pdf/2505.04616)
- [Memory contamination (arXiv 2608.22082)](https://arxiv.org/pdf/2608.22082), [(arXiv 2608.23295)](https://arxiv.org/pdf/2608.23295), [(arXiv 2608.17775)](https://arxiv.org/pdf/2608.17775)
- [NeurIPS 2026 E and D FAQ](https://nips.cc/Conferences/2026/EvaluationsDatasetsFAQ)
- [IEEE T-BIOM author instructions](https://ieee-biometrics.org/publications/t-biom/author-instructions/)
- [CVPR 2027 dates](https://cvpr.thecvf.com/Conferences/2027/Dates)
- [CHI 2027](https://chi2027.acm.org/)
- [IJCB 2027 listing (aggregator)](https://www.beri.net/events/ijcb-2027)
