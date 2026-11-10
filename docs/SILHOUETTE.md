# Silhouettes for re-identification: why Parallax uses skeletons first

Question from the project owner: "I saw there is some silhouette technique for ReID, why are we
not using that?" This note answers it in plain language. It cites only papers and files that were
read while writing it. Where a claim comes from our own measurements, it says so.

## What a silhouette is

A silhouette is the filled-in outline of a person: every pixel that belongs to the body is white,
everything else is black. There is no colour, no texture and no clothing pattern, only the shape.
To get one you run a segmentation model (a network that decides, pixel by pixel, "person or
background") on every frame of the person's track.

Two families of re-identification methods use this shape information.

1. Silhouette based gait recognition. The method looks at how the outline changes while the
   person walks. GaitSet (Chao et al.) treats a walking sequence as an unordered set of frames
   and pools them, so frame order does not matter and frames from different views can be mixed
   (arXiv 1811.06186, abstract read). OpenGait (Fan et al., arXiv 2211.06597) is a code base that
   re-runs many gait methods under one roof and proposes the GaitBase baseline; its paper reports
   that gait recognition performs much worse on in the wild data than on indoor lab data, and
   that some indoor conclusions do not carry over. The follow up paper on DeepGaitV2 and SwinGait
   (arXiv 2303.03301) reports large gains on the in the wild sets Gait3D and GREW. I could not
   confirm from the abstracts that GaitBase or DeepGaitV2 take silhouettes; the OpenGait code
   documentation is where that is stated, so treat that detail as unchecked.
2. Shape based clothes changing person re-identification. Here the target is a normal
   re-identification model that must still work after the person changes clothes. The CAL paper
   (Gu et al., CVPR 2022, arXiv 2204.06890) says that most earlier methods model body shape with
   extra inputs such as silhouettes and sketches, and proposes instead to train on RGB images
   only, with a loss that punishes the model for being able to guess the clothing, so that it has
   to use face, hair, body shape and gait.

## What SkeletonGait and SkeletonGait++ are

SkeletonGait (Fan et al., AAAI 2024, arXiv 2311.13444) is a gait model whose input is a
"skeleton map" instead of a silhouette: the pose keypoints are drawn as soft blobs and lines, so
the picture looks a little like a silhouette but is built from joints only. The paper's
motivation is that silhouettes are not always available in unconstrained scenes. SkeletonGait++
fuses two branches, one on skeleton maps and one on silhouettes, and the paper reports over 85
percent rank 1 on GREW. So the field's own best result uses both, which is the honest answer to
"skeleton or silhouette": they carry different information and they combine well.

The OpenGait skeleton model zoo (`docs/1.1.skeleton_model_zoo.md` in the OpenGait clone, read)
lists SkeletonGait at rank 1 77.4 on GREW-Pose with HRNet keypoints and 38.1 on Gait3D-Pose.
These are the authors' numbers on their data, not ours.

## Why Parallax starts with skeletons

1. The pose estimator already runs. Shared perception runs RTMPose once per frame for every
   module. Skeleton gait costs no extra network pass; it only needs the keypoints that fall out of
   the pipeline for free. Silhouettes need a segmentation network on every frame of every
   person, which is a second heavy model on the lab workstation and one more thing that can fail.
2. Low resolution. Campus CCTV people are often 60 to 150 pixels tall. At that size a
   segmentation mask is blobby and its edges flicker between frames, and gait from a silhouette is
   exactly a study of small changes in those edges. A skeleton with 17 joints degrades more
   gracefully, because a joint location is still meaningful at low resolution. This is an
   engineering argument from how the two representations are built, not something we have measured
   yet; the evaluation plan in Task 2.10 measures it.
3. Privacy and simplicity. A skeleton keeps no texture or appearance, which fits the rule of no
   faces and no names, and keypoints are small enough to log and replay.
4. Licences. OpenGait's code is for academic use only (its README states that it may not be used
   for anything commercial), so every OpenGait derived component is tagged `research` in
   `docs/LICENCES.md`. That applies equally to silhouette models and skeleton models from the same
   code base, so licensing does not favour either one.

## When silhouettes help

* The person changes clothes between days. Appearance colour fails, which is the main cause of
  the weak cross day consistency in `results/module2_campus.json`. The outline of a body in
  tight, ordinary clothes still carries height, build and how the legs swing, so shape is one of
  the few signals that survives.
* Poses are noisy. When the keypoint model mislabels left and right or drops a limb, the skeleton
  channel is wrong, while a silhouette from a good mask is still intact.
* Fusion. SkeletonGait++ shows that skeleton and silhouette branches complement each other.

## When silhouettes hurt

* Loose or bulky garments. A long coat, a shawl, a burqa or a chador changes the outline itself,
  because the outline is the clothing's outline. This matters for Parallax because Task 2.12
  tags concealing garments. A skeleton is also degraded when the legs are hidden, but its errors
  are visible as low keypoint confidence, which the reliability routing can use to abstain. A
  silhouette has no such honest uncertainty: the shape looks confident and is simply a different
  shape. For concealing attire the right behaviour is to abstain, and the skeleton channel makes
  that easier.
* Carried bags and backpacks join the outline.
* Poor segmentation on small, dark, overlapped people. Overlap is common near doors and in
  corridors, and a mask can swallow two people or half of one.
* Cost: one more model in the real time path.

## Recommendation

Keep skeletons as the first gait channel, finish it properly (Task 2.10), and treat silhouettes as
a measured experiment, not a default.

1. Now: SkeletonGait on RTMPose keypoints, with a keypoint shift check against the data it was
   trained on, and routing weights fitted from calibration data.
2. Later, only if the skeleton gait result leaves a gap on the clothes changed subset: add a
   `shape` evidence channel, computed offline on the stored tracklets of flagged people, not on
   every frame. Candidate sources are a silhouette gait model such as GaitBase and the shape
   branch of SkeletonGait++. Both come from OpenGait, so they are `research` only.
3. Do not build the `shape` hook yet. The gallery scores through named channels, so adding a
   third channel later touches `Gallery.score` and the calibration, not the tracklet code. Writing
   an empty class today would be speculative; the plan below says what to measure first.

## Evaluation plan

The plan lives in `docs/IMPLEMENTATION_PLAN.md` under Task 2.10 (silhouette experiment). In short:
compare skeleton gait, silhouette gait and both, per attire stratum, on public CHIRLA and the
public clothes changing gait data, with the pass rule written before the run.
