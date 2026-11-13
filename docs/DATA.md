# Data pipeline

The data pipeline turns raw footage into a frozen, versioned dataset release with a datasheet.
It lives in `parallax/pipelines/data/` and runs with one command:

```bash
parallax data run --manifest configs/data/demo.yaml --out data/releases
```

The result is a folder `data/releases/<dataset name>/` whose `release.json` carries a release id
such as `rel-3d19570ed143a472`. The id is a content hash, so the same inputs always produce the
same id on any machine, and any change to the inputs produces a new one.

## Stages

Stages run in a fixed order. Each one writes `stages/<stage>.json` with a fingerprint of its
inputs; a stage whose inputs have not changed is skipped and reused, so re-running is cheap
and never alters a finished release. `--stages` runs a subset (earlier stages are loaded from
disk) and `--force` re-runs everything.

| Stage | What it does | Main outputs |
|---|---|---|
| `ingest` | Registers every source with site, camera, start time and SHA-256. Missing files are recorded with the reason, never skipped silently. Public datasets are registered by a fingerprint of their file listing. Operator corrections can be pulled from the store. | `stages/ingest.json`, `sources/corrections.jsonl` |
| `gate` | Admits or refuses each source by consent, licence and declared purpose. Gated or agreement-only datasets are refused until `agreement_on_file: true`. Every refusal is logged. | `stages/gate.json` |
| `quality` | Scores only, originals untouched: blur (variance of the Laplacian), exposure (dark and bright fractions), frame gaps from container timestamps, frozen segments. | `stages/quality.json` |
| `restore` | Task-oriented restoration hook. `none` and a CLAHE low-light baseline are implemented. Enhanced copies are written beside the release with a label file; originals are never replaced. | `restored/<video>__<method>.mp4` and `.label.json` |
| `segment` | Splits admitted videos into reference clips, `(video_id, start_s, end_s)` with the matching frame range, and writes no video files. `parallax.pipelines.data.clips.materialise` writes a proxy into the work area only when a stage needs one; `segment.write_proxies: true` writes one per clip for labellers. Output folders inside a footage root are refused. | `stages/segment.json` (and `clips/*.mp4` only with `write_proxies`) |
| `split` | Freezes splits before any labelling: groups are site, camera and day; holdout sites (Site B) go entirely to `holdout_<site>`; existing assignments never move when new footage arrives. Samples a gold seed set and a hidden audit set deterministically. | `splits/frozen_groups.json`, `splits/audit_hidden.json` |
| `annotate` | Agents propose, people verify. A pluggable `Annotator` writes perception tracks; event labels are only ever proposed, with a reason, until a person accepts them. | `annotations/mot/*.txt`, `annotations/cvat/*_mot11.zip`, `annotations/review_queue.jsonl` |
| `release` | Computes the release id and writes the datasheet in Markdown and JSON. | `release.json`, `datasheet.md`, `datasheet.json`, `release_basis.json` |

Every stage is logged to the hash-chained event log (`data.stage`, `data.source_missing`,
`data.consent_refused`, `data.release`), and the release is stored as a `dataset_release`
document. While the pipeline runs, a `<name>@working` document tracks stage progress.

## Manifests

A manifest is a YAML file in `configs/data/`. Two are provided:

* `demo.yaml` points at `data/demo/videos/*.mp4`, the synthetic demo footage. The camera id is
  the file stem without its date (`{camera}`, so `cam01_20260901T090000.mp4` is camera `cam01`)
  and the start time comes from the date in the file name when there is one, otherwise from
  `start_time_fallback`.
* `public.yaml` catalogues the public datasets with their licences and access notes (CUHK Avenue,
  CHIRLA, Market-1501, Celeb-reID, PRCC, Le2i, UR Fall, RSTPReid). CHIRLA, PRCC and RSTPReid are
  refused by the gate until their agreements are accepted and `agreement_on_file` is set.

A video entry looks like this:

```yaml
videos:
  - path: data/siteA/*.mp4         # a file or a glob; {stem}, {name} and {camera} are available below
    site: A
    camera_id: "{stem}"
    start_time: "2026-09-01T09:00:00+05:00"   # or from_filename with start_time_fallback
    consent: granted               # granted | refused | public_dataset
    licence: "NUST consent form v1"
    allowed_uses: [research, training]
```

`purpose` at the top of the manifest is the use being made of the release; a source is refused
if its `allowed_uses` do not include it. `holdout_sites: [B]` sends every Site B clip to
`holdout_B`. Stage settings (`quality`, `restore`, `segment`, `split`, `annotate`) can be set
in the manifest and are part of the release id.

Real recordings of the outside school will involve minors. Their consent records must be in
place before the footage is listed here, and the manifest should name the consent form version
in `licence` so the datasheet shows it.

## Labels: agents propose, people verify

Perception labels are produced by an `Annotator` (`parallax/pipelines/data/annotate.py`):

* `MotionAnnotator` runs anywhere: MOG2 background subtraction, merging of nearby blobs and a
  greedy IoU tracker. It finds moving blobs rather than people, so its output is a starting
  point for correction, not ground truth.
* `PerceptionAnnotator` (`annotator: perception`) uses the platform's own shared perception: a
  person detector followed by ByteTrack. `detector: auto` picks RF-DETR when installed, otherwise
  the YOLOX person detector that ships with `rtmlib` (ONNX, runs on CPU), otherwise the motion
  detector with a loud warning. The detector actually used is recorded as `resolved_detector` in
  the release manifest. Parameters: `detector`, `threshold`, `stride` (run the detector on every
  n-th frame, which keeps a CPU on pace), `min_hits`, `device`.
* `GroundedSAM2Annotator` (`annotator: grounded_sam2`) prompts Grounding DINO with `person.` (and
  optionally `bag.`), turns the boxes into SAM 2 masks, propagates them through chunks of the clip
  and writes each mask's bounding box as a MOT row. Bags get ids from `bag_id_offset` (10000)
  upward. It needs a GPU, the `sam2` package and a checkpoint, so it runs on the lab workstation or
  on Kaggle for public clips (`parallax annotate gsam2-kaggle`, see `docs/ANNOTATION.md`).
  Parameters: `prompts`, `box_threshold`, `text_threshold`, `chunk`, `stride`, `match_iou`,
  `sam2_checkpoint`, `sam2_config`, `gdino_model`, `device`.

Choose the annotator with `annotate.annotator` in the data manifest, and its parameters under
`annotate.params`. `motion` stays the no dependency baseline.

Per clip, tracks are written in the MOT challenge format (`frame,id,x,y,w,h,conf,-1,-1,-1`,
frames counted from 1) and as a zip that CVAT imports with its "MOT 1.1" format. Correct them
in CVAT (`docs/CVAT.md`) and pull them back into the store with `parallax annotate cvat-pull`.

Event labels are scene dependent, so the machine only proposes them, with a written reason and
`status: proposed`. Proposals use the classes of the label schema (`docs/LABELS.md`). A named
reviewer accepts a proposal, edits it to another schema class, or rejects it as normal:

```bash
parallax data review --release data/releases/parallax-demo
parallax data review --release data/releases/parallax-demo --accept prop-1a2b3c4d5e6f --reviewer tamkeen --note "clear fall"
parallax data review --release data/releases/parallax-demo --edit prop-9f8e7d6c5b4a=fight --reviewer sana
parallax data run --manifest configs/data/demo.yaml --stages release
```

Decisions are appended to `annotations/review_decisions.jsonl` and never overwritten. Cutting a
new release after reviewing gives a new release id, because decisions are part of the content.
Accepted and edited proposals are labels; rejected ones are reviewed normal ranges.

### Simulated annotator

`parallax data simulate-review` answers the review queue from a ground truth label file, with a
set error rate, so the measurement path (decisions, releases, agreement, Cohen's kappa, and the
accepted, edited and rejected counts) runs without people:

```bash
parallax data simulate-review --release data/releases/parallax-demo --truth truth.jsonl --error-rate 0.1 --seed 0
```

The truth file holds `anomaly` labels whose `source` names the `clip_id` and a frame range in the
proposals' numbering. A proposal's gold label is the class of the range that overlaps it most,
or `normal`. With probability one minus the error rate the simulator gives the gold label,
otherwise another label chosen uniformly; its seconds per item are placeholders. It writes the
same study table columns as the review screen will (`parallax/pipelines/data/measure.py`).
These numbers test the measurement code and are never reported as annotation results.

## Restoration bake-off

Restoration is judged by the downstream task, not by appearance. `run_restoration_bakeoff`
takes frames, candidate `Restorer` objects and a scoring function (for example detection recall
on labelled frames, or Re-ID rank-1 on enhanced crops) and returns each method's gain over
`none`. Only enable a method in the manifest after it wins this comparison. New methods
(Zero-DCE++, SCI, NAFNet) plug in as `Restorer` subclasses.

## Pushing a release to Kaggle

```bash
pip install kaggle             # or pip install -e '.[data]'
parallax data push-kaggle --release data/releases/parallax-demo --slug <username>/parallax-demo
```

The command writes `dataset-metadata.json`, then runs `kaggle datasets create` the first time
and `kaggle datasets version` afterwards. Datasets are created private. `--public` is refused
unless every admitted source lists `public_release` in its allowed uses, because research
licences such as Avenue's and Market-1501's forbid re-hosting and campus footage of people must
never become public by accident.

## Fetching public datasets

* `python scripts/fetch_avenue.py` downloads CUHK Avenue from the official page when reachable,
  unzips it and writes `data/avenue/frame_labels.csv`. Otherwise it prints manual steps.
* `HF_TOKEN=hf_... python scripts/fetch_chirla.py --export-market` downloads a subset of the
  gated CHIRLA dataset and writes a Market-style export in which sessions act as cameras. Access
  must first be accepted on the dataset page.

## Using the pipeline from Python

```python
from parallax.core.context import Context
from parallax.pipelines.data import run_data_pipeline

ctx = Context.load("configs/sites/demo.yaml")
release = run_data_pipeline(ctx, "configs/data/demo.yaml", "data/releases")
print(release["release_id"], release["counts"])
```

`ctx` may be `None` in scripts that only need files on disk.
