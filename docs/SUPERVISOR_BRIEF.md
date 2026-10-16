# Parallax: status, failures and next steps (supervisor meeting)

8 October 2026. Details: [PROTOTYPE_GUIDE.md](PROTOTYPE_GUIDE.md) (how it works),
[MODULE2_BRIEF.md](MODULE2_BRIEF.md) (Re-ID in depth), [METRICS.md](METRICS.md) (every metric).

## 1. Where the prototype stands

The whole chain runs end to end on a 3-day, 5-camera campus site replayed from recordings:
perception, Module 2 identities, Module 1 falls through a three-tier cascade, Module 3 search,
and the agent investigating alerts with cited evidence. A headless run processes 20,617 frames
at about 94 ms per frame, every agent case replays exactly from the hash-chained log, and every
explanation sentence cites verified evidence.

| Module | Model | Benchmark result | Published reference | On our campus feed |
|---|---|---|---|---|
| 1. Falls | Gradient boosting on RTMPose pose windows | Held-out Le2i Home rooms: precision 1.00, recall 0.65, AUC 0.93 | Le2i results are usually reported on random splits; held-out rooms are harder | 18 of 30 real falls confirmed; 0 confirmed false alarms on 1 hour of office footage |
| 2. Re-ID | CLIP-ReID ViT-B/16, fine-tuned on Market-1501 and CHIRLA | Market-1501 rank-1 0.938, mAP 0.872 | CLIP-ReID: 0.954 / 0.905 | IDF1 0.61, cross-day consistency 0.33 |
| 3. Search | CLIP ViT-B/32 fine-tuned on RSTPReid | RSTPReid rank-1 0.48, rank-10 0.84 | IRRA 0.60 to 0.63, RDE 0.68 | Works on every identified person |
| Agent | gpt-oss-120b on Groq, fallback qwen3.8-27b | Evidential soundness 1.0, replay 1.0 | | 9 cases on the campus run |

## 2. Where we fail, why, and what we propose

### Module 2, re-identification (the main open problem)

| Failure | Evidence | Why | Proposal |
|---|---|---|---|
| Same person gets a new id on another day | Cross-day consistency 0.33; cross-day separability AUC 0.82 | Clothing changes remove the main cue | A skeleton-dynamics channel trained on CHIRLA keypoints; head and body-shape stream; text-guided disentanglement as in DIFFER (CVPR 2025) |
| Same person, different id on another camera the same day | IDF1 0.61; wrong id rate 0.36 | Overhead, seated, partly hidden office crops; models trained on full-body pedestrians | Already: fine-tune on CHIRLA (IDF1 0.51 to 0.61), global consolidation (0.50 to 0.63). Next: quality-weighted evidence, per-camera calibration |
| Clothing-change training made things worse | IDF1 0.44 vs 0.51 | It made different people look alike too | Train clothing invariance on our domain (CHIRLA long-term) instead of celebrity photos |
| No id about a quarter of the time | No-id share 0.25 | Abstaining between thresholds | Acceptable for safety; consolidation fills many later |

### Module 1, anomaly detection

| Failure | Evidence | Why | Proposal |
|---|---|---|---|
| A third of real falls are missed | 18 of 30 confirmed on cam05 | The cheap Tier 1 rule is strict so seated office workers do not trigger it (it was 101 false flags per hour) | Run the trained fall model on every person every 2 s (it is cheap), keeping the rule as a fallback; measure false alarms per camera-hour |
| Only falls and abandoned objects are covered | Avenue walkway anomalies (running, throwing) raise nothing | No runtime for unusual motion or aggression yet | Integrate Sana's Avenue normality memory (micro AUC 0.73) and the v1 aggression head (export cell ready; weak: 40 percent recall) |
| Fall model trained on YOLO keypoints did not transfer | 0.17 false alarm rate when fed RTMPose | Pose model and frame-rate mismatch | Solved by retraining on RTMPose at the live rate |

### Module 3, search

| Failure | Evidence | Why | Proposal |
|---|---|---|---|
| Below published RSTPReid results | Rank-1 0.48 vs 0.60 to 0.69 | Smaller backbone (ViT-B/32), plain contrastive fine-tune, overfits after epoch 5 | IRRA or RDE style training (implicit relation reasoning, noisy-pair handling) |
| Search quality depends on Module 2 | Results are grouped by identity | A split person appears twice; a merged person hides someone | Improves with Module 2 |

### Platform and evaluation

| Gap | Proposal |
|---|---|
| Identity metrics exist only for CHIRLA cameras (walkway and common-room footage has no identity labels) | Label a short stretch, or report those cameras with label-free monitors only |
| No standard benchmark protocol for long-term Re-ID yet | Run CHIRLA's official long-term test protocol and the PRCC test split as gate suites |
| Free API keys rate-limit the agent under bursts | Paid tier or a local fallback model for the demo |
| Datasets are stitched from different sources (CHIRLA office, Avenue walkway, Le2i home) | Declare the zones; record a small campus dataset of our own if time allows |

## 3. Questions for the supervisor

1. Is fine-tuning on CHIRLA sequences that the demo never replays acceptable as "site adaptation"
   for the report, given the same 22 people appear in training and test days (this is CHIRLA's own
   long-term protocol)?
2. Should the evaluation prioritise the official CHIRLA protocol, or our 3-day campus replay (IDF1)?
3. For Module 1, is a missed fall or a false alarm more costly for the use case, so we can set the
   operating point?
4. Is recording a small campus dataset of our own (with consent) in scope before the final demo?

## Sources

[CHIRLA](https://arxiv.org/abs/2502.06681) ·
[CLIP-ReID results](https://www.emergentmind.com/papers/2211.13977) ·
[DIFFER, CVPR 2025](https://openaccess.thecvf.com/content/CVPR2025/papers/Liang_DIFFER_Disentangling_Identity_Features_via_Semantic_Cues_for_Clothes-Changing_Person_CVPR_2025_paper.pdf) ·
[Ortho-ReID (2026)](https://arxiv.org/html/2606.11661) ·
[RSTPReid results, IRRA and RDE](https://ietresearch.onlinelibrary.wiley.com/doi/10.1049/ell2.70437) ·
[Anchor-guided clustering, AI City](https://arxiv.org/pdf/2304.09471) ·
[QA-ReID](https://arxiv.org/pdf/2601.19133)
