# The annotation engine

One pipeline labels one body of footage for every module. Machines propose, a judge checks, and
people decide; anomaly labels are never accepted automatically. The code is
`parallax/pipelines/annotation/` and the command is `parallax annotate`.

The structure follows MAVEN (arXiv 2605.21917): every label is derived from one intermediate
record, never from the raw video, and reviewer corrections feed a refinement loop. Parallax
changes three things. Every model runs locally (on Kaggle for public data, on the lab workstation
for campus data), a separate judge is added and measured, and a hidden gold audit measures the
people too.

## Stages

1. The footage index gives video references (`parallax data index`).
2. Stage 1 perception gives boxes, tracks, poses and objects (shared perception, Grounded SAM 2).
3. The Event Record builder writes one record per unit (`event_record.py`, `records.py`), with a
   scene level (camera, hour, the camera's baseline), a track level (geometry, motion, pose,
   attributes, and for pairs the appearance similarity, gap and co-occurrence) and a clip level
   (short descriptions from a local vision language model, when available).
4. A proposer per task reads only the record fields its spec lists and writes a label, a reason
   and a confidence.
5. The judge runs rule checks on the record (track geometry, time order, co-occurrence, camera
   transit, motion consistency) and, when configured, a model judge from a different family
   than the proposer.
6. Routing sends the item to a person, or auto accepts it only when the spec allows it, the
   judge's false accept rate measured on public data is under the spec's threshold, both judges
   accept and the proposer is confident enough.
7. The review queue orders the human work (plan Task 2.2), and people review in the annotation
   screen (Task 2.3) or in CVAT for boxes and tracks (Task 1.10).
8. Measurement: accuracy against gold, Cohen's kappa, accepted, edited and rejected rates for
   proposer and judge, automation bias, and time per item.
9. Releases freeze the decided labels with a hash, a datasheet and per-module exports.
10. The refinement loop classifies corrections and writes proposed changes for a person to
    approve. Nothing edits its own prompts.

## Label task specs

Each task is one YAML file in `configs/annotation/tasks/`, so adding a task needs no Python.

| Field | Meaning |
| --- | --- |
| `name`, `module` | Task name and the module that uses its labels |
| `unit` | frame, crop, tracklet, tracklet_pair, clip or clip_text |
| `label_type` | A label type from `docs/LABELS.md`; `attribute` names the attribute for attribute tasks |
| `classes` | Allowed values; defaults to the schema classes for the label type |
| `requires` | Event Record fields the proposer may read, as dotted paths such as `pair.similarity` or `tracks[].duration_s` |
| `proposer` | `backend` (rule, transformers, openai_compatible or recorded), `rule` or `model` and `prompt`, and `params` |
| `judge` | `rules` (named checks), optional `model`, and `params` |
| `routing` | `mode` always_human or auto_accept; auto accept needs `max_false_accept`, fixed before any run |
| `view` | identity_pair, attribute, event_clip, description or cvat |
| `quality` | Numbers to report |

The seed tasks are `identity_pair` (Module 2, proposed by Module 2's own calibrated decision),
`event_anomaly` and `event_anomaly_vlm` (Module 1), `attribute_coverage_level` and
`attribute_outer_layer` (Modules 2 and 3), `search_description` (Module 3) and `unknown_cluster`
(naming open-set clusters).

## Commands

```bash
parallax annotate tasks
parallax annotate records --from-store pairs --site configs/sites/chirla.yaml --out runs/ann/pairs
parallax annotate run --task identity_pair --records runs/ann/pairs/records.jsonl --site configs/sites/chirla.yaml
parallax annotate simulate --task identity_pair --gold runs/ann/pairs/gold.json --error-rate 0.1 --site ...
parallax annotate measure --task identity_pair --gold runs/ann/pairs/gold.json --out results/annotation_engine.json --site ...
parallax annotate release --tasks identity_pair --out runs/ann/releases --site ...
parallax annotate refine --task identity_pair --out runs/ann/refine.jsonl --site ...
parallax annotate adapt --task event_anomaly --records examples.jsonl --gold examples_gold.json
```

## Models on Kaggle, public data only

Model proposers and judges for public datasets run as Kaggle batches, because Kaggle cannot
serve an endpoint to the lab and annotation is offline anyway:

```bash
parallax annotate export-batch --tasks attribute_coverage_level --records runs/ann/tracklets/records.jsonl --out runs/ann/batch
parallax annotate kaggle-run --batch runs/ann/batch --batch-slug tamkeensara/parallax-annotation-batch
parallax annotate run --task attribute_coverage_level --records runs/ann/tracklets/records.jsonl --answers runs/annotation/kaggle/output/answers.jsonl
```

`export-batch` refuses any record that is not `public`, and the code running on Kaggle refuses
campus records again on its own. On the workstation, the same specs run directly with the
`transformers` backend or with `openai_compatible --base-url` pointing at a lab server; a campus
record sent to a host outside the lab is refused before any request.

## Person boxes and tracks (Stage 1) and their correction

Three annotators produce the tracks (`parallax/pipelines/data/annotate.py`, chosen with
`annotate.annotator` in a data manifest): `motion` (no dependencies, a baseline), `perception` (the
platform's detector plus ByteTrack, works on CPU) and `grounded_sam2` (open vocabulary masks,
GPU). People correct boxes and tracks in CVAT and not in the Review screen, which is for decisions
(`docs/CVAT.md`). Corrected tracks return to the store with the Stage 1 ids.

Grounded SAM 2 on a public clip on a Kaggle GPU, with the same plumbing as the other Kaggle jobs:

```bash
parallax annotate gsam2-kaggle --clip <public clip> --clip-id avenue_01 --data-source "CUHK Avenue" --public --prompts "person. bag."
```

It refuses a clip that is not declared public, uploads the clip and the code wheel as private
datasets, runs `scripts/kaggle_gsam2_kernel.py` on a GPU and downloads the MOT rows and a run
report.

Verified run (11 November 2026): the first 120 frames of CUHK Avenue `testing_videos/01.avi`, a
public clip, on a Kaggle Tesla T4 with SAM 2.1 large, Grounding DINO tiny and Grounded-SAM-2
commit b7a9c29. It produced 583 boxes in 7 tracks (about 4.9 boxes per frame) in 341 s, which is
0.35 frames per second with chunks of 30 frames. Avenue has no person box ground truth, so this
shows that the pipeline runs on real weights and writes valid MOT rows; it is not an accuracy
number. Person annotator accuracy on CHIRLA is measured with `scripts/eval_person_annotators.py`.

## What the numbers mean

Simulated reviews (`parallax annotate simulate`) test the measurement path and are never
annotation results. Rule proposers are baselines. Numbers from public data describe the public
data and are never reported as campus results.

## From video to labels: the automatic run

`parallax annotate auto` takes video and writes every label type of `docs/LABELS.md` without a
person in the loop. It is for getting a first, fully traceable set of machine labels that people
then review. Nothing it writes is final, except that boxes, tracks and poses are marked `auto`
because the schema says they are automated and audited.

```bash
parallax demo footage                                   # the synthetic demo videos, once
parallax annotate auto --site configs/sites/demo.yaml --out runs/auto_demo
parallax annotate auto --site configs/sites/campus_auto_chirla.yaml --out runs/auto_chirla --start-s 60 --end-s 90
parallax annotate auto --index <index folder> --footage-root <footage> --clips clips.jsonl --out <work area>/auto
parallax data validate-labels runs/auto_demo/labels      # accepts a folder
```

Options limit the work: `--start-s` and `--end-s` give a window in every video, `--max-videos` and
`--max-frames` cap the run, and `--vlm-base-url` points at a vision language model server on the
lab network (without it the model steps are skipped and the manifest says so). A site whose
`data_class` is `campus` refuses any model host outside the lab network before anything is read,
and the output folder may never be inside a footage folder.

### What happens, in order

1. Frames are sampled from each video. Shared perception finds people (and carried objects), a
   tracker gives each person a track id, and a pose model gives 17 keypoints.
2. Module 2 cuts each track into pure tracklets (it checks that one track is one person), embeds
   them and gives each a verdict: `known` (matched an existing id), `unknown` (a new provisional
   id such as P17 is created) or `ambiguous` (two ids fit about equally, so no id is given).
3. The cascade watches for falls and abandoned objects and records the events it flags.
4. Event Records are built: one per clip chunk of each video and one per tracklet. Every label is
   derived from a record and carries its id (`event_record_id`).
5. The engine runs its proposers and judges on the records (identity pairs, anomaly clips and,
   with a lab model server, attributes and descriptions), routes each item, and builds the review
   queue.
6. Labels are written to `labels/machine/<type>.jsonl`, checked against the schema, and listed with
   a SHA-256 in `manifest.json`. A label a person decided in the review screen goes to
   `labels/human/` with status `human_final`; the two folders are never mixed.

Every stage and every skipped step is an entry in the hash-chained event log in `work/eventlog.jsonl`.

### Which stage and model produces which label

| Label | Stage | Produced by | Status |
| --- | --- | --- | --- |
| `person_box` | 1 perception | The site's detector (RF-DETR, or ground truth boxes on CHIRLA and the demo, or motion as fallback) | auto |
| `track` | 1 perception | ByteTrack on those boxes | auto |
| `pose` | 1 perception | RTMPose (or ground truth keypoints on the demo) | auto |
| `object` | 1 perception | The detector's carried object classes | auto |
| `identity` | 2 Module 2 | Appearance embedder plus gait, with the verdict, score, margin and channel reliability | proposed |
| `tracklet_purity` | 2 Module 2 | The purity check: a cut where appearance jumps near another person | proposed |
| `identity_pair` | 5 engine | Rule on Module 2's own calibrated similarity, then rule judges | proposed (auto only after the judge is measured) |
| `attributes` | 2 and 5 | Colours from the foreground mask of the crops; `coverage_level` and `outer_layer` need a lab model | proposed |
| `description` | 5 engine | A template over the colours; a lab Qwen3-VL model when configured | proposed |
| `anomaly` | 3 cascade and 5 engine | Tier 1 and Tier 2 rules, and the motion rule over clip records | proposed, never final |
| `search_query` | none | Not produced: an operator question with known positives needs a person | skipped |

Ambiguous identities are not written as labels (the schema needs an id). They are listed in
`withheld.jsonl` with their candidate ids, so none is lost.

### What the manifest tells you

The manifest lists the videos, window and sampling, the models that ran and which of them are
stand-ins (histogram appearance, heuristic gait, the persistence fall rule, ground truth boxes),
every stage with its counts and time, every skipped step with its reason, and every file with its
count, status counts and hash. Labels from stand-ins and from synthetic footage test the pipeline;
they are never results.
