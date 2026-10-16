# What every metric means

Every number on the Training results tab, what it measures, how to read it, and where Parallax
stands. "Higher is better" unless the row says otherwise. Values are from 7 and 8 October 2026.

## Module 2: re-identification

### Retrieval metrics (scoring one model on a benchmark)

A query image is compared with a gallery of images; the model ranks the gallery by similarity.

| Metric | What it measures | How to read it | Parallax value |
|---|---|---|---|
| **Rank-1** | Share of queries whose single best match is the same person | The headline benchmark number | Market-1501: 0.939 (Market model), 0.938 (CHIRLA-adapted). Celeb-reID: 0.656 (clothing-change model). CHIRLA long-term: 0.488 |
| **Rank-5, Rank-10** | Same person anywhere in the top 5 or 10 | How often a human scanning a short list would find the person | Market-1501 rank-10: 0.987 |
| **mAP** (mean average precision) | How high *all* correct gallery images are ranked, averaged over queries | Stricter than rank-1: a model can get rank-1 right but bury the person's other images | Market-1501: 0.878 (Market model), 0.872 (CHIRLA-adapted); Celeb-reID: 0.280 |
| num_query, num_gallery | Size of the test | Checks the full benchmark protocol was used | Market-1501: 3,368 queries, 15,913 gallery images (full protocol) |

Published reference: CLIP-ReID ViT-B/16 (the recipe Parallax follows) reports rank-1 0.954 and
mAP 0.905 on Market-1501, so Parallax's training is close to the paper on its own benchmark.

### Calibration values (the decision thresholds stored with a model or a site)

| Value | What it is | Parallax value |
|---|---|---|
| **tau_accept** | Similarity above which a tracklet is matched to a known person | Campus site: about 0.57 to 0.65 depending on the model |
| **tau_reject** | Below this the person is treated as new; between the two thresholds the system abstains ("ambiguous", no id) | Campus: about 0.22 to 0.28 |
| **margin_ambiguous** | Needed lead over the second-best person; a near tie is not accepted | 0.02 |
| **camera_norm_lambda** | How much of each camera's average appearance is subtracted (removes camera colour cast) | 0.4 |
| **EER** (equal error rate) | The error rate where false accepts equal false rejects on pairs | Campus day 1: about 0.28, meaning one in four pairs is confused at that point |
| **FAR / FRR at accept** | False accept rate / false reject rate on pairs at tau_accept | Lower is better for each; they trade off |
| **top1_identity_accuracy**, genuine_pairs, impostor_pairs | Training-time calibration statistics on held-out identities | Market model: 0.914 top-1 on held-out identities |

### System metrics (the whole chain on the 3-day campus replay)

| Metric | What it measures | How to read it | Parallax value |
|---|---|---|---|
| **IDF1** (MTMC) | Share of person-time where the system's id agrees with the true person, after matching each true person to one system id across all cameras and days | The standard multi-camera tracking score; penalises both splits (one person, two ids) and merges (two people, one id) | 0.21 at the start, 0.61 now (office cameras, CHIRLA-adapted model). Target in our suite: 0.70 |
| **IDP / IDR** | Identity precision (of the ids shown, how many are right) and recall (of the person-time, how much carries the right id) | IDF1 is their harmonic mean | 0.64 / 0.58 |
| **Wrong id rate** | Share of identified person-time that carries someone else's id. Lower is better | The number an operator cares about most: a wrong id misleads | 0.36 |
| **Cross-day consistency** | Of people seen on several days, the share who kept one id across days | The long-term problem in one number | 0.33 (was 0.10) |
| **Unknown new id rate** | Of first-time people, the share correctly given a new id | Open-set behaviour | 0.75 to 1.0 |
| **ID switches, splits, merges** | Counts of id changes on a person, one person split into several ids, several people merged into one | Lower is better | Shown in Evaluation runs |
| **Live accuracy** | Share of person-frames where the label shown on screen is that person's own id | What the operator sees live | 0.45 (was 0.16) |
| **Live no-id share** | Share of person-frames showing "..." or "new?" | Lower is better, but a blank is better than a wrong id | 0.25 |
| **Separability AUC** | For two tracklets, the chance that a same-person pair scores higher than a different-person pair. 0.5 is chance, 1.0 is perfect | Measures the appearance model alone, before any decision rule | Same day 0.95 to 0.98; across days 0.82 to 0.85 (CHIRLA-adapted); 0.68 to 0.70 for the Market model |

## Module 1: anomaly detection (falls)

| Metric | What it measures | How to read it | Parallax value |
|---|---|---|---|
| **Window AUC** | Over 2-second pose windows, the chance a fall window scores above a normal one | Model quality before any threshold | 0.928 on held-out Le2i Home rooms (RTMPose model); 0.923 for Sana's converted model |
| **Video recall** | Share of fall videos that raise an alarm | Missed falls are dangerous | 0.65 on Home rooms |
| **Video precision** | Share of alarms that are real falls | False alarms erode trust | 1.00 |
| **Video false alarm rate** | Share of fall-free videos that alarm. Lower is better | | 0.00 on Home rooms; 0.10 on UR Fall everyday videos (5-fold cross-validated) |
| **cv_video_f1** | F1 of recall and precision over 5 cross-validation folds of the training videos | Used to pick the threshold | 0.90 |
| **threshold** | Fall probability above which a window counts | | 0.9085 |
| **persistence (persist)** | Consecutive windows that must exceed the threshold before an alarm | Suppresses single-window spikes | 2 windows |
| **False flags per camera-hour** | On footage with no falls, how often each stage fires. Lower is better | Tier 1 flags, after Tier 2, confirmed alerts | Office cameras: 1.8 / 0.9 / 0 per hour (was 101 / 13 / 7 with the old rule) |
| **Falls caught on cam05** | Real falls in the Le2i Home_01 clips | End-to-end recall of the cascade | 18 of 30 confirmed, 1 sent to the agent |

## Module 3: text-to-person search

| Metric | What it measures | How to read it | Parallax value |
|---|---|---|---|
| **Rank-1 / recall@1** | For a text description, the right person is the top result | Headline number for RSTPReid | 0.4825 (gate reproduced it exactly on the laptop) |
| **Rank-5, Rank-10** | Right person in the top 5 or 10 | What an operator scanning results sees | 0.729 / 0.845 |
| **MRR** (mean reciprocal rank) | Average of 1/position of the first correct result | 1.0 means always first | 0.589 |
| **Zero-shot** | The same CLIP before fine-tuning | Shows what training added | Rank-1 0.072, so fine-tuning added about 0.41 |
| **Exact image** | Only the exact described image counts, not any image of the person | A stricter variant | 0.189 |
| **Training history** | Loss and validation rank-1 per epoch | Best epoch was 5 of 10; later epochs overfit | Validation rank-1 peaked at 0.366 |

Published reference on RSTPReid rank-1: IRRA 0.60 to 0.63, RDE 0.675, the best 2025 methods about
0.68 to 0.69. Parallax's 0.48 is below them; they use larger alignment heads and noisy-pair
handling.

## Agent and the whole chain

| Metric | What it measures | Parallax value |
|---|---|---|
| **Evidential soundness** | Share of explanation sentences that cite only verified claims (unsupported sentences are removed) | 1.0 |
| **Replay success** | Share of cases that re-run from the event log alone to the identical verdict | 1.0 (9 of 9) |
| **Insufficient rate** | Share of cases the agent closed as "insufficient evidence". Not good or bad alone: abstaining is correct when evidence is thin | 0.33 to 0.69, higher when the free Groq keys are rate-limited |
| **Escalation rate** | Share of Tier 1 flags that reached the agent | 0.67 |
| **Score drift** | Change in mean event score between the first and second half of a run | Label-free warning sign |
| **Latency per frame** | Time to process one frame on the laptop with the perception cache | About 94 ms |
