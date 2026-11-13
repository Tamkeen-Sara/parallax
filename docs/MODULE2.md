# Module 2: long-term, open-set, multi-person re-identification

Owner: Tamkeen Sara. Code: `parallax/modules/reid/`.

The task is multi-target multi-camera tracking (MTMC) over days: every person in every
non-overlapping camera receives one pseudonymous global id that stays the same across cameras
and across days, including after a change of clothes, while people never seen before receive a
new id instead of being forced onto an existing one.

## Pipeline

1. **Shared perception** gives, per camera, ByteTrack tracks with boxes and RTMPose keypoints.
2. **Tracklet preparation** (`tracklets.py`).
   - Occlusion: each observation records how much of its box is covered by another person.
     Covered observations still extend the track but do not update appearance.
   - Purity check: each clean observation is compared with the running mean of its segment. Two
     consecutive jumps beyond `purity_split_threshold` cut the track into two tracklets. This
     repairs ByteTrack identity swaps when two people cross.
   - Adaptive crop selection: a crop is kept only if its similarity to every kept crop is below
     `adaptive_tau`, so a still person contributes few crops and a turning person several.
   - Gait segment: keypoints over walking frames (hip moving, body upright).
3. **Two channels.** Appearance is the quality-weighted mean of kept crop embeddings, after
   per-camera normalisation (subtract a share of each camera's mean embedding). Gait is a
   descriptor of the keypoint sequence. Each channel has a reliability: visibility and number
   of good crops for appearance; walking length and keypoint confidence for gait.
4. **Reliability routing** (`gallery.py`, `Gallery.score`). The appearance weight decays with
   the time since the identity was last seen (half-life `routing_half_life_hours`), because
   clothes change between days; the gait weight grows correspondingly. With neither channel
   reliable, the score abstains.
5. **Joint assignment.** Tracklets that close within `assignment_window_seconds` are assigned
   together with the Hungarian algorithm. Tracklets that overlap in time cannot take the same
   identity, and an identity seen elsewhere at an overlapping time is infeasible. Cameras whose
   views overlap are declared in `reid.overlap_groups`; within a group, being seen on another
   camera at the same time does not rule a match out, and simultaneous tracklets are decided one
   after another so the second can join the identity the first created. On CHIRLA a person is on
   two cameras at once about half the time. Each tracklet also has a "new identity" option scored
   at `tau_reject`.
6. **Verdicts.** Known: score at least `tau_accept` and no plausible runner-up within
   `margin_ambiguous`. Unknown: nothing above `tau_reject`, so a new provisional id is created.
   Ambiguous: anything in between, or no reliable channel; no id is assigned and the candidates
   are kept for the orchestrator.
7. **Bounded profiles.** Each identity keeps at most `max_outfits` appearance prototypes (merged
   when nearly identical, least recently matched evicted) and one running gait signature.
8. **Provisional merging.** Two identities, at least one still provisional, that were never seen
   at the same time and match strongly on both channels are merged, and stored tracklets are
   relabelled.

## Companion prior (Task 2.11)

Joint assignment uses co-occurrence as a constraint. The companion prior adds the positive side: if
A has walked with B on several days, an ambiguous tracklet that walks beside a reliably identified A
is slightly more likely to be B than a stranger. It lives in `companion.py` and `Gallery._companion_pass`.

- Edges. After each verdict, two tracklets on one camera that stay within `companion_max_distance`
  box heights of each other, moving with the same heading and similar speed, for at least
  `companion_min_seconds`, add shared seconds to the edge between their identities, per day. Only
  confident verdicts take part, so a verdict that rested on the prior never strengthens it.
- An edge counts only with at least `companion_min_days` distinct days, and each day's evidence halves
  every `companion_half_life_days`, so a queue, a lift or an old habit does not create a companion.
- The bonus goes to an ambiguous tracklet's candidates that are companions of an anchor, a known tracklet
  walking with it. It is capped at `companion_bonus_steps` calibrated steps (one step is
  `margin_ambiguous`), scaled by the edge strength, and applies only when the raw score is already within
  one bonus of `tau_accept`. It cannot enrol anyone and cannot move an identity another tracklet took.
- The verdict is marked `companion_supported`, keeps `companion_reliability_factor` of its reliability,
  does not update the appearance or gait profile, and the event log records the anchor and the edge
  strength. The tracklet document served to the API keeps only the flag.
- `reid.companion_prior` turns it off (the default) for ablation. It is an inferred association between
  pseudonyms, used inside matching only and never shown to an operator. Edges are stored as
  `companion_edge` documents, follow identity merges, can be dropped with `CompanionGraph.forget`, and
  must not outlive the identities they link. The team and supervisor must agree before it runs on campus data.
- Limits. Walking together is detected on one camera at a time, so people who stand together are not
  edges, and a group of three or more makes several edges. Whether a site has companions at all
  depends on the data: `scripts/companion_probe.py` counts repeating pairs in a stored run.

## Calibration protocol

Thresholds are fitted on labelled data the system is not tested on (`calibrate.py`).
`tau_accept` and `tau_reject` come from replaying the calibration tracklets through the gallery,
batch by batch as the live module decides them, for a grid of thresholds, and keeping the pair
with the most correctly identified seconds, where a wrong id costs twice a missing one. The
accept threshold never drops below the pairwise floor (the equal-error threshold or 1 percent
pairwise false accepts, whichever is higher), because a calibration day rarely contains the
clothing changes of later days. The same replay decides whether per-camera normalisation helps.
`margin_ambiguous` comes from the genuine-minus-best-impostor gap.

The earlier rule took `tau_accept` from the pairwise floor alone. On the 3-day campus site with
the trained appearance model that left 61 percent of tracklets ambiguous: MTMC IDF1 0.28 against
0.49 with the replayed thresholds, with the synthetic demo unchanged (IDF1 0.87, wrong id rate
0.001). For the demo,
`parallax reid calibrate` uses day 1 only and day 2 is the test. On real data, calibrate on the
gold seed set of the calibration split. Thresholds from a bundle's `calibration.json` apply until
a site calibration exists.

## Evaluation

The `mtmc-identity-demo` suite scores the stored tracklets against ground truth: MTMC IDF1
(identities matched globally over every camera and day), identity precision and recall, splits,
merges, wrong-id rate, whether newcomers received new ids, and cross-day consistency. Retrieval
suites (Market-1501, Celeb-reID, CHIRLA long-term) score the appearance bundle on its own.

## Measured on the synthetic demo (ground-truth boxes, weight-free channels)

Calibrated on day 1 (19 genuine and 92 impostor pairs: equal error rate 0.02, false accepts at
`tau_accept` 0.011). Over both days: IDF1 0.87, identity precision 0.999, recall 0.77, one split,
no merges. All three people who changed clothes were re-linked on day 2 through the gait-led
route; the day-2 newcomer received a new id and kept it across all three cameras. The remaining
misses are honest abstentions (similar outfits within a session) and the person who falls, whose
gait is unusable.

Two diagnostics worth keeping in the report:
- Cross-camera appearance similarity for the same person is about 0.62 after normalisation and
  impostors sit below 0.35, but across days with changed clothes the genuine mean falls to 0.24
  and one impostor pair reaches 0.92 (two people in the same outfit). This is the quantitative
  case for the gait channel and for time-dependent routing.
- With background-subtraction detection instead of ground-truth boxes, the colour baseline's
  equal error rate rises to 0.22 and IDF1 falls to 0.27, because merged blobs and loose boxes
  corrupt crops. The production detector and the trained appearance bundle replace both.
