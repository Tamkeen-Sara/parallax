# Running on real footage

The synthetic demo exists so every pipeline can be tested anywhere. For the supervisor demo and
for any reported number, use real footage. The proposal names CHIRLA and CUHK Avenue as the
demonstration site before the campus data arrives.

## 1. Install the production perception stack (GPU workstation)

```bash
pip install -e '.[serve,perception]'
```

This installs RF-DETR (detection, Apache-2.0) and rtmlib (RTMPose, Apache-2.0). Both download
their weights on first use.

## 2. Get the footage

- **CHIRLA** (multi-camera office video, ground-truth identities across cameras and months,
  clothing changes, CC BY 4.0): accept the access conditions on the Hugging Face dataset page
  `bdager/CHIRLA`, create a token, then `HF_TOKEN=... python scripts/fetch_chirla.py`.
- **CUHK Avenue** (single walkway camera with annotated anomalies, research use):
  `python scripts/fetch_avenue.py`, or follow the manual steps it prints.
- **MEVA** (optional, CC BY 4.0, 29 indoor and outdoor cameras, free from AWS) with the **MEVID**
  annotations (158 people, 598 outfits, nine dates) is a strong second option for cross-day,
  clothing-change Re-ID at scale.

## 3. Write a site file

Copy `configs/sites/demo.yaml` to `configs/sites/chirla.yaml` and change:

```yaml
site: chirla
cameras:
  - {camera_id: cam01, name: <name>, location: <place>, source: data/chirla/<video>.mp4, start_time: 2023-05-02T10:00:00}
  # one entry per recording; repeat a camera_id for recordings on other days
perception:
  detector: rfdetr
  pose: rtmpose
  sample_fps: 5
reid:
  embedder: auto              # uses the promoted reid/appearance bundle when there is one
  site_calibration: runs/calibration/reid_chirla.json
store:
  url: sqlite:///runs/chirla/parallax.db
  evidence_dir: runs/chirla/evidence
  eventlog_path: runs/chirla/eventlog.jsonl
```

`start_time` matters: it puts recordings from different days on one clock, which is what the
cross-day routing and the co-occurrence constraints rely on. If the file name contains a stamp
like `20230502T100000`, it is read automatically.

## 4. Ground truth for the identity suite

The MTMC suite needs ground-truth identities. Write a sidecar JSON next to each video with the
same stem (`<video>.json`) in the format used by the synthetic footage:
`{"frames": {"<frame index>": [{"id": "<person>", "bbox": [x1, y1, x2, y2]}]}}`. Convert CHIRLA's
annotations to this format once; the pipeline then attaches the ground-truth id to each tracklet
by box overlap, whichever detector is running.

## 5. Calibrate, run, evaluate

```bash
parallax reid calibrate --site configs/sites/chirla.yaml --days 1
parallax serve --site configs/sites/chirla.yaml
parallax eval run --suite mtmc-identity-demo --site configs/sites/chirla.yaml
```

## 6. Indexing the campus footage (read only)

The campus footage folder is the only copy, so nothing writes inside it. Every command below
refuses an output folder inside the footage root, snapshots the tree (relative path, size and
modification time) before and after, and reports any change. Set `PARALLAX_FOOTAGE_ROOTS` to
the footage folder on the workstation so every Parallax command also refuses to write there, and
deny write rights on the folder with `icacls`.

```bash
# 1. Metadata audit and digit-only name inspection (names, sizes and container headers only).
python scripts/footage/audit_footage.py "D:/footage" --out work/audit
python scripts/footage/inspect_bare_names.py "D:/footage" --out work/bare
# 2. Turn the inspection into a resolver for counter names (creation_time tag, then file order).
parallax data resolve-bare-names work/bare/bare_names.csv --out work/resolver.csv
# 3. Build the footage index: one row per video with its start time and where it came from.
parallax data index "D:/footage" --out work/index --resolver work/resolver.csv
```

The three recorders name files in three styles: a label with a start stamp (`stamped`), digits
that encode the time (`digits_timestamp`), and digits that are a counter (`digits_counter`).
Counter names get their start from the resolver, labelled `creation_tag`, `order` (weaker,
chained from the previous file) or `manual` (rows a person adds, which always win). A file with
no resolved start is still indexed but marked `unresolved` and left out of every time based
feature. Camera codes F01 to F10 come from `configs/sites/campus_cameras.yaml`; the real folder
names stay in the audit's private mapping on the workstation.

## 7. The two campus sites

Footage enters through the data pipeline only (`parallax data run`), which applies the consent
and licence gate, freezes splits by camera and day before any labelling, and keeps the second
institution entirely held out. Never place campus footage in this repository.
