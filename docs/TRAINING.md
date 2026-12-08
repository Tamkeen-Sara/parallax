# Training: from a Kaggle notebook to a production model

Every model the platform runs arrives as a **bundle**: a zip with `manifest.json`, the weight
files, `eval.json` and `calibration.json` (contract in `docs/CONTRACTS.md`, section 2). Training
happens on Kaggle's free GPUs, the platform runs on the lab workstation, and the bundle is the
only thing that crosses between them. This page explains the loop and how each module gets its
model into it.

## The loop in one picture

1. **Train** on Kaggle (or locally). The run ends by calling `export_bundle`, which writes
   `/kaggle/working/bundle.zip` and refuses to write an invalid one.
2. **Pull** the output to the workstation.
3. **Import**: `Registry.import_bundle` checks the manifest, the per-file SHA-256 hashes and the
   module contract, then stages the version under `artifacts/<module>/<component>/<version>/`.
4. **Gate**: the evaluation gate (`parallax.pipelines.evaluation.gate.run_gate`) runs every gate
   suite in `configs/suites/` for that module against the staged version and promotes it only
   if every suite passed and nothing regressed.
5. **Serve**: modules load whatever version is marked production.

Every step writes to the hash-chained event log, and local training runs also write a
`training_run` document to the store, so any production model can be traced back to its
config hash, data fingerprint, code commit and the machine it was trained on.

## One-time setup

On the workstation:

```bash
pip install -e '.[train,data,dev]'      # torch, open_clip, onnx, the kaggle CLI, pytest
```

Then create a Kaggle API token (kaggle.com, Settings, API, Create New Token) and save it as
`~/.kaggle/kaggle.json` with `chmod 600 ~/.kaggle/kaggle.json`. Your Kaggle account must have a
verified phone number, otherwise Kaggle refuses GPU and Internet for pushed notebooks.

On Kaggle, open each dataset page you will attach (for example Market-1501) once and accept its
rules. If you want the notebook to upload the bundle to Hugging Face as well, add a secret named
`HF_TOKEN` with write scope under Add-ons, Secrets, and attach it to the notebook.

## Module 2: training the appearance model

The training code lives in `parallax/pipelines/training/`, not in a notebook. The Kaggle notebook
`notebooks/kaggle/parallax_reid_train.ipynb` is about twenty lines: install the repository,
read the config, call `run_training(config)`, print the metrics, check the bundle.

The recipe (`configs/training/reid_clip.yaml`) is the CLIP-ReID stage two baseline sized for a
T4: CLIP ViT-B/16 image tower from `open_clip` with its position grid resized to 256x128 crops,
identity cross entropy with label smoothing on a BNNeck plus batch-hard triplet loss over P x K
batches (16 identities x 4 images), Adam with linear warmup then cosine decay, and fp16 mixed
precision. After training it evaluates rank-1, rank-5 and mAP, fits the runtime thresholds on
held-out identities, exports ONNX (opset 17, dynamic batch, input `images`, output `embeddings`)
and checks the ONNX output against torch with onnxruntime before writing the bundle.

### Fully automatic

```bash
parallax train run --config configs/training/reid_clip.yaml --backend kaggle
```

This pushes the notebook with the config embedded, polls until it finishes (printing each
status change), downloads the output, finds `bundle.zip` and stages it in the registry. The
kernel slug and the attached datasets come from the `kaggle:` section of the config; override
the slug with `--slug owner/kernel-name`. Then gate it:

```bash
parallax bundle list
parallax bundle promote reid appearance <version>     # runs the gate, which decides
```

### Step by step

```bash
parallax train kaggle-push   --slug tamkeensara/parallax-reid-train --config configs/training/reid_clip.yaml
parallax train kaggle-status --slug tamkeensara/parallax-reid-train --wait
parallax train kaggle-pull   --slug tamkeensara/parallax-reid-train          # downloads and imports
```

`kaggle-push --dry-run` writes the kernel folder to `runs/kaggle/<owner>__<kernel>/push/`
without pushing, which is a good way to inspect exactly what Kaggle will run. `--set key=value`
overrides any config value (dotted keys work, for example `--set calibration.target_rate=0.02`),
and `--smoke` caps epochs and steps for a quick end-to-end check on Kaggle itself.

You can also open the notebook on Kaggle by hand: upload `parallax_reid_train.ipynb`, attach the
dataset, switch on GPU and Internet, and run all cells. The result is the same
`/kaggle/working/bundle.zip`, which you download and import with
`parallax bundle import bundle.zip`.

### Locally on the workstation

```bash
parallax train run --config configs/training/reid_clip.yaml --set datasets.0.root=data/market1501
```

A numeric part in a dotted key indexes a list, so `datasets.0.root` is the first dataset's
root. You can also leave the Kaggle root as it is: when it does not exist, the trainer searches
`./data` for a folder with the Market-1501 layout. A local run also records a `training_run` document and an event log
entry, and stages the bundle unless you pass `--no-import`.

### Datasets and where they are found

Each entry under `datasets:` has a `format`:

| Format | Layout | Notes |
|---|---|---|
| `market1501` | `bounding_box_train`, `query`, `bounding_box_test`, names `0002_c1s1_000451_03.jpg` | id `-1` (junk) dropped; id `0` (distractors) kept in the gallery only |
| `celebreid` | `train`, `query`, `gallery`, names `<pid>_<n>_...` | no camera ids, so the second field is a pseudo camera |
| `folder` | `root/<identity>/<images>`, optionally under `train`, `query`, `gallery` | for CHIRLA crops; camera from a `c<digits>` token in the file name if present |
| `synthetic` | generated on the fly in Market-1501 layout | tests and smoke runs only |

`use: train`, `eval` or `both` decides whether the dataset contributes training identities,
evaluation numbers, or both. When a configured `root` does not exist the trainer searches
`/kaggle/input` and `./data` for a folder with the right structure, preferring paths that
mention the dataset name, because the inner folder name differs between Kaggle mirrors.

### What the thresholds mean

The runtime compares a tracklet with known identities by cosine similarity. On a calibration
split of training identities held out from training (10 percent by default):

* `tau_accept` is the equal error rate threshold, where the false accept rate (impostor pairs
  scoring at or above it) equals the false reject rate (genuine pairs scoring below it).
* `tau_reject` is, by default (`reject_rule: frr`), the threshold below which only 1 percent of
  genuine cross-camera pairs fall, so opening a new identity under it rarely splits a real
  person. With `reject_rule: far` it is the threshold where the false accept rate is 1 percent.
  That threshold lies above `tau_accept` whenever the equal error rate is above 1 percent, which
  would invert the accept and reject lines, so `tau_reject` is always clamped to at most
  `tau_accept`. Both raw thresholds are kept in `calibration.json` as `tau_frr_target` and
  `tau_far_target`.
* `margin_ambiguous` is the 25th percentile of the gap between the best and the second best
  identity, over validation queries whose best identity is correct.
* `far_at_accept`, `frr_at_accept`, `far_at_reject`, `frr_at_reject` and `eer` are recorded so the
  operating point can be judged, not just used.

Thresholds fitted on benchmark identities are a starting point. Re-check them on site footage.

## Adopting an existing notebook: the export cells

Notebooks that teammates already wrote do not need rewriting. Paste the matching snippet from
`notebooks/kaggle/` as the last cell and run it. Each snippet installs `parallax` if it is
missing, reads the objects your notebook already has, and writes a bundle zip into
`/kaggle/working` (or `/content` on Colab).

Each snippet finds your objects with `_pick("NAME", "other_name", ...)`, which tries the names
in order. If your notebook calls something differently, put your name first in that list or
replace the call with your variable. The comment block at the top of each snippet lists every
name it reads.

| Snippet | Writes | Points at |
|---|---|---|
| `export_cell_module1.py` | `bundle_anomaly_fall.zip`, `bundle_anomaly_aggression.zip` | the fitted fall classifier (scikit-learn), the aggression probe (scikit-learn) or head (`torch.nn.Module`), feature recipe names, window lengths, frozen thresholds (or validation scores to choose them by maximum F1), persistence windows |
| `export_cell_module2_existing.py` | `bundle_reid_appearance.zip` | the fine-tuned image encoder (`torch.nn.Module`), its input size and normalisation, validation embeddings with person and camera ids (or ready thresholds in `CALIBRATION`), printed metrics |
| `export_cell_module3.py` | `bundle_search_text_image.zip` | an `open_clip` model (both towers are built from it), or separate image and text encoders, plus the tokenizer file and `MIN_SCORE` |

For Module 1, give the feature recipe a name (`FALL_FEATURES`, for example `pose-window-v3`) and
change that name whenever the feature computation changes, so the runtime and reviewers can
tell which feature computation a model expects.

For Module 2's `nazar-module2.ipynb`, point `ENCODER` at the fine-tuned encoder, not at the
separately loaded "pretrained" baseline. If the notebook holds a Hugging Face token in
`HF_TOKEN`, the snippet also uploads the zip to `tamkeenSara/nazar-memory` under
`module2/bundles/`.

## Wrapping loose files

When a notebook already finished and cannot be rerun, download its weight files and describe them
in a small YAML file next to them:

```yaml
module: anomaly
component: fall
name: le2i-urfall-pose-window
files:
  model.joblib: fall_classifier.joblib      # name inside the bundle: path relative to this file
io: {features: pose-window-v3, window_seconds: 2.0}
calibration: {threshold: 0.62, persistence_windows: 2}
metrics: {le2i_cv: {f1: 0.91}}
training: {datasets: [{name: le2i}, {name: urfall}], notebook: parallax_m1_v3}
```

```bash
parallax bundle wrap fall_spec.yaml --out runs/wrapped/fall
parallax bundle import runs/wrapped/fall.zip
```

Accepted files are ONNX, scikit-learn pickles (`.joblib`, `.pkl`), NumPy arrays (`.npy`,
`.npz`), TorchScript (`.pt`) and tokenizer or config files. The framework is inferred from the
extensions unless `framework:` is given. Two conversions to ONNX are supported because they are
mechanical: TorchScript (add `convert: {from: torchscript}` and an input size), and a plain state
dict when `convert.builder: package.module:function` names a function that builds the model.
Anything else should be exported to ONNX in the notebook, where the model class is defined.
`wrap` warns about keys the runtime adapter expects but the spec does not provide.

## Importing, gating and promoting

```bash
parallax bundle validate bundle.zip             # contract check only, nothing is changed
parallax bundle import bundle.zip               # validate and stage
parallax bundle import bundle.zip --promote     # stage, then run the gate
parallax bundle list                            # versions, status and headline metrics
parallax bundle promote reid appearance <version>            # run the gate for a staged version
parallax bundle promote reid appearance <version> --force --note "why"
```

The gate decides promotion on evidence: `promoted`, `rejected`, or one of `no_evidence`,
`insufficient_evidence` and `error`, in which case the version stays staged. If the gate package
is not installed, `--promote` refuses rather than promoting untested. `--force` is the manual
override; it is logged with actor `operator` and your note, so it stays visible in the audit trail.
All commands take `--site configs/sites/<site>.yaml` to choose which registry, store and log
they act on; without it they use `configs/sites/demo.yaml`, or default settings if that file
does not exist.

## Running any notebook on Kaggle

Notebooks that are not training configs (perception caches, data converters, the component
reproductions of Phase A, smoke tests) run with one command:

```bash
parallax kaggle run notebooks/kaggle/parallax_smoke.ipynb --gpu --datasets owner/a,owner/b --out runs/kaggle/smoke
```

It builds the Parallax wheel from the current commit (uncommitted edits stay on your machine unless
you pass `--include-uncommitted`), publishes it as a new version of the private code dataset
`<you>/parallax-code`, puts an install cell in front of the notebook (or install lines in front of a
`.py` script), pushes the kernel with the datasets, GPU and Internet settings you gave, waits, and
downloads its output into `<out>/output`. `<out>/run.json` records the commit, the datasets, the
kernel version, the start and end times, the duration, the status and every file that arrived; a
failed run keeps its record and its log there too. Each run also adds one line to
`runs/kaggle/index.jsonl`.

Derived public datasets go up with `parallax kaggle dataset create <folder> --slug owner/name
--data-class public` (private unless `--public`) and `parallax kaggle dataset version <folder> --slug
owner/name --data-class public -m "what changed"`. Campus data never goes to Kaggle: the command
needs `--data-class public` every time, and it refuses a folder inside a footage root or a folder
whose manifest declares `data_class: campus`.

Kaggle runs at most two GPU sessions per account at a time, and a queued version counts as a
session even while it waits. If GPU runs stay "Queued" for hours while CPU runs start at once, a
stuck version holds the slots: pushing any new GPU kernel then fails with "Maximum batch GPU session
count of 2 reached". Deleting the stuck kernel (`kaggle kernels delete -y <owner>/<kernel>`) frees
them; deleting a single version does not work in kaggle 2.2. Plan GPU runs two at a time.

A kernel pushed while its new code dataset version is still being processed can also stay queued
for hours with no error, even with both slots free. The runner therefore waits 90 seconds after the
code upload before it trusts the dataset's "ready" status, and `parallax kaggle wait` reports a
kernel still queued after an hour as stuck. To recover a stuck run, delete the kernel and push its
existing folder again, which reuses the code already uploaded:
`kaggle kernels push -p runs/kaggle/<run>/push --accelerator NvidiaTeslaT4`, then `parallax kaggle wait --out runs/kaggle/<run> --slug <owner>/<run>`.

Three more causes were found on 8 December 2026, and the runner now guards against each of them.
First, a kernel that only sets `enable_gpu` waits in the queue of Kaggle's default GPU; the same
kernel pushed with `--accelerator NvidiaTeslaT4` started within 30 seconds. Every GPU push in the code
base now names its GPU type (`kaggle.with_accelerator`, applied inside `KaggleCLI.run`). Second, an
earlier run attached as a kernel source that ended in an error cannot be attached, and Kaggle drops
it at push time with only a warning; the runner refuses such a source before it uploads anything and
treats the warning as a failure. Third, a GPU run is refused when less than an hour of the weekly
GPU quota is left (`kaggle quota`). If a run is still queued after ten minutes in spite of this, the
runner deletes the kernel and pushes it again on the other GPU type, up to three pushes
(`--queue-failover-min`, `--max-pushes`). It deletes only a kernel the run created itself, because
deleting a kernel with earlier versions would lose their output.

## Checking the pipeline without a GPU

```bash
parallax train run --config configs/training/reid_smoke.yaml --set output_dir=runs/training/smoke
pytest tests/test_training*.py tests/test_bundle*.py
```

The smoke config trains a tiny random CNN on a generated Market-1501-format dataset and goes
through every stage, including ONNX parity and the bundle, in a few seconds on CPU with no
downloads. Its numbers only show that the plumbing works.

## Troubleshooting

* **`the 'kaggle' command was not found`**: `pip install kaggle` on the workstation and open a
  new shell.
* **`no Kaggle API credentials found` or `401`**: create a new token and save it as
  `~/.kaggle/kaggle.json` with mode 600.
* **`403` on push**: verify your phone number on Kaggle (needed for GPU and Internet), accept
  the rules of every attached dataset on its web page, and check that the slug's owner is you.
* **`404` on status or output**: the slug is wrong, or the kernel has never been pushed.
* **The run failed on Kaggle**: `parallax train kaggle-pull --slug ... --no-import` downloads the
  output folder, which contains the `.log` file with the traceback. `run --backend kaggle` does
  this automatically before reporting the failure.
* **`dataset 'market1501' not found`**: the dataset is not attached, or its layout differs
  (for example a zip inside the dataset). Print `os.listdir('/kaggle/input')` in a cell and fix
  `datasets[].root`.
* **`could not load CLIP ViT-B/16 weights`**: Internet is off. Turn it on, or attach a dataset
  with the checkpoint and set `backbone_weights` to its path.
* **Out of GPU memory**: lower `P` (keep `K` at 4) or the input size.
* **Running out of session time**: the log prints each epoch's duration; lower `epochs`.
* **`ONNX output differs from torch`**: the bundle is not written. A layer behaves differently
  in eval mode or an operator exported wrongly; report the max difference in the log.
* **`bundle rejected: hash mismatch`**: a file changed after export, often from unzipping and
  re-zipping by hand. Import the original zip.
* **`--promote` refuses**: the evaluation gate package is not installed on this machine. The
  bundle is staged; promote it later, or use `promote --force` with a note.
