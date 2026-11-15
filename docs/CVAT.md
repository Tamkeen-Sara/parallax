# CVAT: correcting boxes and tracks

CVAT is the one place where person boxes and tracks are corrected (plan Task 1.10). The code is
`parallax/pipelines/annotation/cvat.py`, the commands are `parallax annotate cvat-push` and
`parallax annotate cvat-pull`, and CVAT itself runs from `docker-compose.cvat.yml`.

## Why boxes and tracks are corrected in CVAT and not in our review screen

A box editor with interpolation is a large product on its own. A person has to drag corners, step
frame by frame, copy a box forward, let the tool interpolate between two key boxes, split and merge
tracks, mark occlusion and undo any of it. CVAT has done this for years and does it well, so
rebuilding it would cost months and be worse. Our Review screen is for decisions: is this pair the
same person, which clothing attributes apply, is this clip a fall. Those are short answers that
the annotation study needs to time and compare, and a screen we own can hide the gold items and log
every second. CVAT is for geometry, the Review screen is for decisions, and the two meet in the
store because every corrected track keeps the id of the Stage 1 track it came from.

## Who produces what

1. Stage 1 gives tracks: `perception` (RF-DETR or the YOLOX person detector with ByteTrack, runs on
   CPU), `grounded_sam2` (GPU) or `motion` (no dependencies). The tracks are MOT files.
2. `cvat-push` writes a proxy clip into the work area and uploads it with the tracks.
3. A person corrects the task in CVAT.
4. `cvat-pull` reads the corrected tracks back into the `Store`.

Free self hosted CVAT has no tracking auto annotation function that we rely on, so, as the plan
allows, Stage 1 runs outside CVAT and its tracks are imported into CVAT.

## Data rules

* The footage folder is never mounted into CVAT. CVAT only ever sees proxy clips written under the
  work area. `prepare_clip` refuses a work area inside a footage root (`FootageGuard`), and its
  manifest holds a before and after snapshot of every protected root.
* On a campus site (the default) the CVAT address must be on the lab network. A public host is
  refused. Run CVAT on the lab workstation.
* Credentials are read from the environment variables `CVAT_USERNAME` and `CVAT_PASSWORD`. The
  address is `annotation.cvat.base_url` in the site file, or `PARALLAX__ANNOTATION__CVAT__BASE_URL`.

## Start CVAT

CVAT release `v2.82.0` (published 5 November 2026; the tag was checked on GitHub). Its own compose
file starts about ten containers, so ours includes it at the pinned tag instead of copying it.

```bash
docker compose -f docker-compose.cvat.yml up -d
docker compose -f docker-compose.cvat.yml exec cvat_server python3 manage.py createsuperuser
```

CVAT is then at http://localhost:8080. Set the credentials for the platform:

```bash
export CVAT_USERNAME=<superuser>
export CVAT_PASSWORD=<password>
export PARALLAX__ANNOTATION__CVAT__BASE_URL=http://localhost:8080
```

The first start pulls several gigabytes of images. Use `docker compose -f docker-compose.cvat.yml down`
to stop, and add `-v` only if you want to delete CVAT's data.

## Round trip

```bash
# Stage 1 on a CHIRLA clip, which is public data with ground truth boxes. The MOT file is written by the annotators.
parallax annotate cvat-push --video <clip.avi> --clip-id chirla_s0_c1 --mot <stage1.txt> --annotator perception \
    --work runs/cvat_work --site configs/sites/chirla.yaml
# Correct the task in the browser, then:
parallax annotate cvat-pull --clip-id chirla_s0_c1 --reviewer annotator-3 --site configs/sites/chirla.yaml
```

What is stored, in the `Store`:

* `annot_track` with id `<clip_id>/<track_id>`: `rows` of `[frame, x, y, w, h, keyframe, occluded]`,
  `origin` (`auto`, `corrected`, `new` or `removed`), and `produced_by` (the Stage 1 annotator and
  the hash of its MOT file, the CVAT task id and format, the reviewer, the import time).
* `annot_task` with id `<clip_id>`: the CVAT task, the proxy hash and the scale between proxy and
  source pixels, and, after the pull, a summary of how many tracks were unchanged, corrected, new
  or removed.

Every step appends to the event log: `cvat_clip_prepared`, `cvat_task_created`,
`cvat_video_uploaded`, `cvat_tracks_imported_to_cvat`, `cvat_annotations_exported`,
`cvat_tracks_imported_to_store`.

Track ids survive the round trip. The default format is "CVAT for video 1.1" XML, where each box
carries the attribute `parallax_track_id`, so an edited track keeps its id. A track drawn from
scratch in CVAT has no such attribute and receives a new id above all existing ones. With
`--format mot` the "MOT 1.1" zip is used instead, which is simpler but CVAT renumbers the tracks,
so ids are mapped back by mean box overlap with the Stage 1 tracks (IoU at least 0.5).

Boxes are scaled down for the proxy (`annotation.cvat.proxy_width`, default 640 pixels) and scaled
back to source pixels on import. Frames are 1-based in our MOT files and 0-based in CVAT, and the
proxy keeps every frame of the clip.

## Status of this integration

Run against a real CVAT v2.82.0 on 16 November 2026, on a public clip (Avenue test video 01, first 20 seconds, 50
Stage 1 motion tracks). Push, pull and an edit made through the CVAT API all work: with no edit every track came
back unchanged with its id, and after one track was moved, 49 were unchanged and 1 was corrected. Three differences
from the mock server were found and fixed in `CvatClient`:

* The annotation upload must not carry a `filename` query parameter, or CVAT looks for a file sent earlier by its
  resumable upload and answers "No such file were uploaded".
* CVAT calls the video XML format "CVAT 1.1" when importing and "CVAT for video 1.1" when exporting.
* A "CVAT for video 1.1" export arrives as a zip holding annotations.xml, and the id attribute must be mutable
  (per box), because CVAT treats an immutable attribute as a property of the whole track and drops box level values.

Further checks on the same day, all on public Avenue footage:

* A box dragged with the mouse in the CVAT web page (headless Chromium driven by Playwright, then Ctrl+S) was read
  back as 1 corrected track with 49 unchanged.
* The MOT 1.1 format on the full 58 second clip: 213 tracks, ids mapped back by overlap, all unchanged.
* A 10 minute clip (15,212 frames, 2,475 tracks, 19 Avenue videos joined): the push took 3.5 minutes, the pull 38
  seconds, and every track came back unchanged with its id.

The source video must live outside the work folder, because the footage guard treats the folder of a source video as
read only and refuses to write into it. Not yet done: a human annotator's full working session, and a clip with
hundreds of hand corrections.
