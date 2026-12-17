# Defence notes: concealing attire, Pakistani attire, annotation pipeline status, and improvements

## 1. How to defend the concealing attire and local attire claims

The honest state, per your own 15 December checklist (claims 4 and 5): this is designed and coded,
not yet measured on real data. Do not present it as tested. Here is how to present it so an
untested claim still reads as rigorous, not as a gap you forgot about.

### What to say about the mechanism, which is real and already built

1. **Attire is an evaluation axis, never a decision input.** `check_no_attire` in
   `docs/CONTRACTS.md` refuses any alert rule or watchlist reason that reads a clothing attribute.
   The only place attire appears in the live platform is Module 3's search attributes and the
   admin-only `Concealing.tsx` evaluation page. If asked directly "does the system treat covered
   people differently", the honest and strong answer is: it cannot, by construction, because no
   alert or identity decision code path reads an attire field at all.
2. **Coverage level is already a real, measured stratification, just on a small sample.** The
   ground truth pilot on D001 and D006 (file 04, section 4) already splits people into "open",
   "partial" and "full" coverage groups and reports detection recall separately for each. This is
   the actual concealing-attire evaluation design running on real campus footage today, at pilot
   scale (72, 18 and 1 person in each group). Say plainly: "the evaluation axis exists and has
   already produced its first real numbers; the sample is one classroom and 46 to 45 people, not
   yet large enough to report a confidence interval."
3. **The mechanism that would make the system robust to concealment is reliability routing with
   abstention, not gait.** The proposal leaned on gait as the answer to concealed appearance; gait
   has since moved to a research-only ablation (section 2.2 of file 03), so that specific defence
   no longer holds as stated. The real, current defence is Module 2's reliability routing: when a
   channel's evidence is weak (a covered face, a heavily occluded body), that channel's weight
   drops and the system either leans on whichever channel still has reliable evidence or abstains
   into an "ambiguous" verdict rather than forcing a guess. This is a principled design answer even
   without an accuracy number yet, and it is a more honest one than still citing gait.
4. **Face recognition and concealment are in direct tension, and that tension is exactly why face
   is fused, never used alone.** A covered head defeats the face channel specifically; fusing it
   with appearance, and routing around it when its reliability is low, is the designed response to
   that, not a coincidence of the architecture.

### What to say about Pakistani local attire and RQ2

- The measured, real evidence you have today is adjacent, not direct: Module 2's own clothing-
  change benchmark (MEVID) shows appearance-based re-identification rank-1 falling from 94 percent
  (same outfit, Market-1501) to 3.5 to 6.0 percent across a change of outfit. This is a Western
  public dataset, not a Pakistani attire study, but it is real, measured evidence that appearance-
  based re-identification is already known to be fragile to clothing variation in general, which
  is the premise RQ2's local-attire hypothesis builds on. State it as supporting evidence for why
  the hypothesis is worth testing, not as evidence the hypothesis is already confirmed.
- The IUST modest-attire benchmark is cited in the gap analysis as a public proxy for exactly this
  question, but it has not been downloaded and your models have not been run on it yet (15 Dec
  checklist, item 2 and Part 2 claim 4). If asked for a number here, say directly: "we identified
  the right public benchmark, we have not run on it yet, it is scheduled before the January
  ground-truth freeze."
- Local fine-tuning on SEECS footage, the actual test of RQ2 for Pakistani campus conditions
  specifically, is gated on the frozen ground truth release (January 2027) on purpose, so that
  fine-tuning never happens on unverified labels. This is a sequencing decision, not a stalled
  task; say so.

### One line to have ready if pressed for a number tonight

"We have not run a concealing-attire accuracy number on Pakistani dress yet. What we have is the
evaluation axis already wired into the pipeline and already producing its first numbers on real
footage at pilot scale, a reliability-routing design that is the actual mechanism for handling it,
and a measured, if indirect, public-data result showing why the underlying problem is real. The
direct number is scheduled once ground truth coverage labels exist at scale."

---

## 2. Annotation pipeline: where it stands, in plain terms

The engine itself is built and running, not a prototype: Event Records as the unit of work, YAML
task specifications, a mix of rule-based and model-based judges, a routing layer that sends
uncertain proposals to a human review queue, versioned dataset releases, and a refinement loop that
feeds corrected labels back in. It runs end to end on both public and campus footage today.

What has been measured, as of tonight:

- On public data: description proposals (168 of 200 accepted), outer-layer attribute proposals (68
  of 100 long coats correctly flagged), and a known weakness in the identity-pair judge found and
  since re-measured (199 of 200 accepted in an earlier pass; the fixed judge's rerun on 600 public
  pairs now gives 0.617 agreement and a 0.585 false accept rate on the 461 pairs that carry a gold
  label).
- On real campus footage, for the first time tonight: the pilot scoring against D001 and D006
  (file 04, section 4) is the annotation pipeline's own output being checked against hand-labelled
  ground truth, pooled precision 0.8204, pooled recall 0.6023, with attribute agreement reported
  per attribute rather than as one blended number.

What is still open: the comparison study against other automatic labellers (RF-DETR versus
YOLO, DETR or SSD baselines, by condition), which was meant to replace the original "time saved
against manual labelling" claim, since nobody has actually timed a manual labelling pass to compare
against; the share of proposals accepted, edited and rejected by human reviewers, read from the
review logs; and freezing a small dataset v1 (manual clips plus reviewed proposals) with a hash and
a datasheet. None of these need new code, they need someone to run the existing scripts and read
the existing logs, which is why your own checklist marks them MD rather than January.

---

## 3. Improvements for the next phase: V-JEPA on campus data, and campus fine-tuning

Frame these as the two concrete, already-scoped next steps, not as new ideas introduced at the
defence.

### V-JEPA 2 scene normality on campus footage

The extraction script (`scripts/jepa/vjepa_campus.py`) is written and already picks the correct
6,054 clips from the real campus inventory; it is unit-tested, not yet run. Once it runs on the lab
GPU (or as a private Kaggle campus batch job, the route approved 14 to 15 December), the intended
output is a per-camera normality score from frozen V-JEPA 2 features, with the held-out room (CR5)
used the same way it is used everywhere else in this project: never tuned on, only checked against,
to show whether a normality signal trained on four rooms generalises to a fifth it has never seen.
The stated next step after that, in your own plan, is to try it as an additional Tier 1 signal only
once it demonstrably beats the per-camera thresholds already in use on labelled events, which keeps
it from replacing a working signal with an unproven one.

### Fine-tuning on campus data

Every module's public-data baseline is in place (file 04). Campus fine-tuning for Modules 1, 2 and
3 is deliberately gated on the frozen ground truth release v1 (January 2027), not on compute or
code; the training pipeline and the bundle promotion path (`parallax bundle import --promote`)
already accept a campus-trained bundle the same way they accept a public one, so no new
infrastructure is needed once the dataset is ready. The honest reason to give if asked why this is
not done already: training on an unfrozen, still-growing ground truth set risks quietly
invalidating every evaluation number measured against it so far, which is exactly the trap the
freeze date exists to avoid.
