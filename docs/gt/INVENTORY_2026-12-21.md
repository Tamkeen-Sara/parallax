# Footage quality inventory, 21 December 2026

## What this is

`scripts/gt/inventory.py` walks the read-only campus footage share and records, per file, a
keyframe-level quality scan (frame times, scene-change points, brightness, frame rate,
resolution, duration, and any decode error) into a resumable cache
(`work/gt_inventory/scan_cache.jsonl`). It never writes into the footage share itself; it is
read only, guarded the same way every footage-reading script is.

The scan was started to check the whole share for quality problems (corrupt files, wrong frame
rate, dark or frozen footage) before using any of it for ground truth or for V-JEPA. It was
stopped tonight, before finishing the whole share, to use the clean block already scanned as the
subset for tonight's V-JEPA run. This page is the record of exactly what was scanned, what it
found, and how to pick the scan back up later.

## Result at the point it was stopped

- **2,495 files scanned, 1,156.32 hours of footage represented, 0 quality errors.**
- No corrupt file, no decode failure, no frame rate or resolution anomaly turned up in any file
  scanned so far.

### The clean block used for tonight's V-JEPA subset

A complete week, 23 to 30 November 2026 (six weekdays, the weekend skipped), across every camera,
each with a full operating day of footage:

| Camera | Files |
|---|---|
| CR#1 | 91 |
| CR#2 | 93 |
| CR#3 | 89 |
| CR#4 | 113 |
| CR#5 | 125 |
| CR#6 | 104 |
| CR#7 | 110 |
| UG CR GF (corridor) | 531 |
| UG CR Outside | 52 |
| UG Outside (entrances) | 40 |
| **Total** | **1,348 files, 480.09 hours** |

This is the block to cite as the V-JEPA subset: one full week, every camera, zero quality errors.

### Everything scanned before that week

Earlier dates and cameras scanned before the November week batch:

| Camera | Files |
|---|---|
| CR#1 | 205 |
| CR#2 | 202 |
| CR#3 | 203 |
| CR#4 | 219 |
| CR#5 | 227 |
| CR#6 | 91 |
| **Total** | **1,147 files, 676.23 hours** |

## What was not scanned

The scan covers roughly 45 percent of the share by this measure. The remaining footage (other
weeks and months not yet reached) has not had its quality checked. This was an explicit,
approved trade-off: finish the V-JEPA run tonight on the proven-clean November week, and verify
the rest of the share's quality on a later day, after the defense.

## How to resume the scan later

Run the same command again:

```bash
.venv/Scripts/python.exe scripts/gt/inventory.py \
  --footage "\\10.3.16.75\mfrazabsds23" \
  --out work/gt_inventory \
  --cameras-map configs/sites/campus_cameras.yaml
```

It reuses `work/gt_inventory/scan_cache.jsonl` and only scans files not already in that cache, so
nothing scanned tonight is redone. Before it resumes the keyframe scan itself, it first rebuilds
the full footage index with ffprobe over the whole share, which takes roughly 40 to 50 minutes on
this network, so budget about an hour before new scan progress appears.
