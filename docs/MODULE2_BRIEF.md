# Module 2 in one read: architecture, research, results, and why long-term Re-ID is hard

Written for preparing the supervisor meeting. Metric definitions are in [METRICS.md](METRICS.md);
implementation detail in [MODULE2.md](MODULE2.md).

## 1. The job
l
Give every person a pseudonymous id (P1, P2, ...) that stays the same across cameras and across
days, including after a change of clothes, without ever being told who anyone is (open set: new
people appear all the time), and show that id live on the camera wall.

## 2. The architecture we follow

```mermaid
flowchart LR
  A[Person boxes and tracks<br/>per camera] --> B[Tracklet builder<br/>one stay of one person]
  B --> C[Appearance model<br/>CLIP-ReID ViT-B/16, 512-d]
  B --> D[Gait signature<br/>from RTMPose keypoints]
  C --> E[Gallery match<br/>reliability-routed fusion]
  D --> E
  E --> F[Joint assignment<br/>Hungarian, space and time constraints]
  F --> G[Verdict: known, new or ambiguous]
  G --> H[Offline consolidation<br/>every 5 minutes]
  B --> I[Live label while in view]
```

| Stage | What happens | Why |
|---|---|---|
| 1. Tracklets | Each local track becomes a tracklet: one stay of one person in one camera. Long stays are cut into 40 s chunks so seated people still get an id. A purity check cuts the track if its appearance suddenly jumps while another person is close (a tracker swap). | Video-based Re-ID works on tracklets, not single images: averaging many crops is more stable. |
| 2. Appearance | CLIP-ReID ViT-B/16 embeds each crop into 512 numbers; the tracklet keeps a few diverse crops and a quality-weighted mean. | CLIP-ReID (AAAI 2023) is a strong, simple, reproducible image Re-ID baseline built on a foundation model. |
| 3. Gait | A heuristic gait signature from keypoints when the person walks long enough. | The only clothing-invariant cue we have; it is weak, so its weight is low. |
| 4. Gallery scoring | Each identity keeps up to 4 "outfits". A tracklet's score against an identity is the best outfit similarity, after subtracting each camera's average colour cast, fused with gait. The weight of appearance decays with time since the identity was last seen (clothes change between days). | Bounded memory, multiple looks per person, and a principled fall-back to gait across days. |
| 5. Joint assignment | Tracklets that close together are assigned jointly with the Hungarian algorithm under hard constraints: two people seen at once are never one id; one person cannot be in two places at once unless the cameras overlap (`overlap_groups`); a move between zones (office, walkway, home) needs at least 5 minutes. | Standard multi-camera tracking constraints; they remove impossible matches. |
| 6. Verdict | Known if the best score is above `tau_accept` with a clear lead; new if nothing is above `tau_reject`; otherwise ambiguous (no id, candidates kept for the agent). | Open set, and abstaining is safer than a wrong id. |
| 7. Calibration | Thresholds are chosen per site on day 1 only, by replaying day 1's decisions through the gallery and keeping the thresholds with the most correctly identified time (a wrong id counts double). Later days are the test. | Thresholds must come from data the system is not tested on. |
| 8. Consolidation | Every 5 minutes of footage, past decisions are revisited: ambiguous tracklets join an identity when they now clearly match it, and identities that are clearly one person are merged, always under the same constraints. History (People, Ask, trajectories) is relabelled. | Winning multi-camera systems cluster and re-assign globally instead of deciding once (AI City Challenge). |
| 9. Live labels | While a person is in view, a tentative label is shown and kept stable; one id is never shown on two boxes in one frame. | What the operator sees. |

### The model and its training (the Module 2 notebook)

- **Recipe**: CLIP-ReID stage two without prompt learning: CLIP ViT-B/16 image encoder, identity
  cross-entropy with label smoothing on a BNNeck, batch-hard triplet loss, P x K sampling, warmup
  then cosine decay, fp16 on a Kaggle T4. Exported to ONNX with its calibration as a bundle.
- **Three trained versions**:

| Version | Training data | Market-1501 rank-1 / mAP | Result on our office footage |
|---|---|---|---|
| 2026.10.06-060501 | Market-1501 | 0.939 / 0.878 | IDF1 0.51, cross-day consistency 0.10 |
| 2026.10.07-061608 | Market-1501 + Celeb-reID + PRCC (clothing change) | 0.932 / 0.862 | Worse (IDF1 0.44): it scores different people more alike |
| **2026.10.07-182420 (used now)** | Market-1501 + 11,778 crops of CHIRLA office sequences the demo never replays | 0.938 / 0.872 | **IDF1 0.61, cross-day consistency 0.33** |

## 3. Results so far (3-day campus replay, CHIRLA office cameras)

| Step | IDF1 | Note |
|---|---|---|
| Colour histogram stand-in | 0.18 | Baseline without a trained model |
| Market-1501 model | 0.21 | |
| + overlapping-camera rule | 0.28 | CHIRLA people are on two cameras at once half the time |
| + replay calibration | 0.49 | The old thresholds left 61 percent of tracklets ambiguous |
| + offline consolidation | 0.63 (0.51 office only) | Repairs splits after the fact |
| + CHIRLA-adapted model | **0.61 office only** (vs 0.51) | Domain adaptation, the largest single gain on the hard cases |

## 4. Why long-term and clothing-change Re-ID is hard here

1. **Appearance is mostly clothing.** Image Re-ID models learn colour and texture of clothes;
   when clothes change, the strongest cue disappears. Across days the same person scored about
   0.26 against 0.16 for different people with the Market model, almost no separation (AUC 0.68).
2. **Domain gap.** Benchmarks (Market-1501, PRCC, Celeb-reID) are full-body, mostly upright
   pedestrians. Our office footage is overhead, seated, partly hidden by desks, and small. Crops
   under 120 pixels tall matched the same person at 0.43 against 0.72 for large crops.
3. **Clothing-change training did not transfer.** It taught the model to ignore clothes, so it
   also scored different people more alike (0.33 against 0.16), which hurt same-day matching
   (AUC 0.77 against 0.92) more than it helped across days.
4. **Weak second channel.** Our gait signature is heuristic; most office people sit, so there is
   little walking to measure. A learned gait model (SkeletonGait) was academic-licence only and
   hurt on CHIRLA.
5. **Online decisions.** Each tracklet was decided once, when it closed, against a small gallery.
   Consolidation now revisits decisions, which helped (0.50 to 0.63).

## 5. What current research does (2024 to 2026) and what we take from it

| Direction | Examples | What we implement | Status |
|---|---|---|---|
| Train on the target domain | CHIRLA ships training and test splits per scenario | Fine-tune on CHIRLA sequences the demo never replays | Done, the biggest gain on hard cases |
| Decide globally with constraints | AI City Challenge winners: anchor-guided clustering, spatio-temporal re-assignment | Offline consolidation, overlap groups, zone travel times | Done |
| Clothing-invariant cues | DIFFER (CVPR 2025, text-guided disentanglement), Ortho-ReID (2026), skeleton-dynamics GCNs (2025), body shape and head streams | Heuristic gait only | Next: a skeleton channel trained on CHIRLA keypoints |
| Quality-aware matching | QA-ReID (2026) | Crop quality recorded per tracklet | Filtering by quality was unstable; use as a weight, not a filter |
| Foundation-model features | CLIP-ReID, VLM-based Re-ID | CLIP-ReID ViT-B/16 | Done |

## 6. Benchmarks: where we stand against published work

| Benchmark | Published | Parallax | Comment |
|---|---|---|---|
| Market-1501 rank-1 / mAP | CLIP-ReID ViT-B/16: 0.954 / 0.905 | 0.938 / 0.872 | Close to the paper; our recipe omits prompt learning |
| PRCC clothes-changing rank-1 / mAP | Ortho-ReID (2026): 0.744 / 0.702; DIFFER (CVPR 2025) about 0.69 / 0.65 | Not evaluated separately (PRCC was in training) | Next step: evaluate on the PRCC test split |
| Celeb-reID | Published methods mostly report the easier Celeb-reID-light variant (Ortho-ReID 0.791 rank-1) | 0.656 rank-1, 0.280 mAP on full Celeb-reID | Not directly comparable; full Celeb-reID is harder |
| CHIRLA long-term | Benchmark released 2025 with baseline protocols | 0.488 rank-1 on our small export (Market model) | Next step: run the official CHIRLA test protocol |
| Multi-camera tracking IDF1 | AI City 2023 winner 0.954 (warehouse, synthetic, calibrated cameras, fixed clothes) | 0.61 on 3-day office with clothing changes | Different problem: ours spans days and clothing changes |

## 7. Where it still fails, and what to do

| Failure | Why | Possible solutions |
|---|---|---|
| Same person, new id across days | Clothing change removes the main cue | Skeleton-dynamics channel from RTMPose keypoints trained on CHIRLA; head and body-shape stream; text-guided disentanglement (DIFFER style) |
| No id about 25 percent of the time | Scores between thresholds; poor crops | Weight evidence by crop quality; per-camera thresholds; more consolidation passes |
| Wrong id about 36 percent of identified time | Look-alike people in similar office clothes | Stricter merges in consolidation; camera-pair calibration; appearance plus gait agreement before merging |
| Walkway (Avenue) people linked to office ids | Different datasets; walkway is hours from most office sightings | Zones already rule out fast moves; declare that the zones share no people for the demo |
| Evaluation only on CHIRLA | Only CHIRLA has identity labels | Run the official CHIRLA long-term protocol and the PRCC test split as gate suites |
