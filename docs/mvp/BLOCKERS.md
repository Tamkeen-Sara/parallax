# Phase A blockers and deviations

Each entry is something in `PHASE_A_SPEC.md` that cannot be done exactly as written, what was done
instead, and the decision that is still open. Newest first.

## Module tasks on site A (proposed 12 December 2026, M1 and M3 accepted 13 December 2026, P3 accepted 15 December 2026)

Team decision of 13 December 2026, given by Tamkeen Sara as team leader: the M1 and M3 decisions below are
accepted. Team decision of 15 December 2026: the P3 decision is accepted.

### M1: identity truth per clip on site A

M1 asks for MTMC IDF1, the wrong id rate, cross day and clothing change consistency on the MEVID
cameras of site A. MEVID gives person, outfit and camera per tracklet but no clip or time (D1 above),
so no per clip identity truth exists on site A. Option 3 of D1 is already measured: the M1 table on
CHIRLA (`results/m1_face_channel_chirla_b.json`, site B) and MEVID's own query and gallery protocol,
including clothing change, in `results/components.json` (C2). Site A also gains its first labelled
identity pairs from the P4 review (`scripts/p4_site_a_loop.py`), which gives a wrong id rate on a
reviewed sample but not MTMC IDF1.

Decision (accepted): M1 is measured on site B and on MEVID's protocol; on site A it reports only the wrong
identity rate on the P4 reviewed pairs. Options 1 and 2 of D1 stay open for Phase B if time allows.

### M3: attribute retrieval on site A

Site A has no attribute labels, so attribute retrieval cannot be scored there. The attribute model is
scored on the PA-100K test split through the platform's own preprocessing (gate suite
`search-attributes-pa100k`, mA 0.794, macro F1 0.641), and text search on RSTPReid.

Decision (accepted): M3's attribute measure is the PA-100K suite, and no attribute score is claimed for site A. Scoring on site A would need a
labelled sample, which the annotation engine can propose and a person review, as in P4.

### P3: transition times on site A

Transition time error is now measured (`results/trajectory_meva_a.json`), but site A's second day
holds only 3 moves between modelled cameras and none is confirmed by GPS, so the number cannot be
read as accuracy.

Decision (accepted 15 December 2026): report the measure with its count (3 moves) and keep the feasibility prior off in M1 (its file,
`data/meva_a/transitions.json`, is not written, so Module 2 runs without it today) until a
site has enough confirmed moves.

## P1. Alert engine (7 December 2026)

### The phone half of the acceptance needs a Firebase project

The engine, the five kinds, the rules, the lifecycle and web delivery are done and tested, and each
kind fires from a scripted signal (`POST /api/alerts/test-signal`). Push delivery is written
against the Firebase Cloud Messaging HTTP v1 API and tested with a fake sender, but reaching a test
phone needs a Firebase project, a service account file and a web app registered for push on the
phone, which only the team can create. Open: create the project, set the three
`PARALLAX__ALERTS__` values from `.env.example`, and run the acceptance on site A.

### Push on a campus site (decided 7 December 2026)

Firebase is a Google service outside the lab network, and CLAUDE.md rule 3 forbids sending text
derived from campus footage to an external service. Decision: a content-free push is allowed on a
campus site. The notification is a fixed message and the alert id only, and the phone opens the
alert on the lab server. `alerts.push_on_campus: false` keeps a campus site's alerts in the web app.

### The web screens (closed 13 December 2026)

This entry said the alert centre, the toasts and the rules editor waited for the U1 design. The design was
approved on the canvas named in `docs/mvp/IA.md`, which draws Alerts on a phone. The rules editor
(`/admin/rules`) was built on 10 December. The alert centre was not: until 13 December `/monitor/alerts`
listed anomaly events only, so the other four kinds never showed there, nobody could resolve an alert or
mark a false alarm, and no toast announced one. It now reads the alert engine and follows the approved
phone design, on Tamkeen's request of 13 December 2026. Two points differ from the drawing. A card has a
button that cuts the clip on demand instead of a picture, because an alert never carries pixels. The third
tab is named Closed, because it holds false alarms as well as resolved alerts.

## D1. MEVA site A (7 December 2026)

### The Kaggle Dataset is the output of a Kaggle run

The spec asks the notebook to publish the subset "as the private Kaggle Dataset
`parallax-meva-site-a`". A Kaggle notebook cannot create a Dataset from its own output through the
API unless the account's API key is stored inside the notebook, and keys are never put in pushed
code (CLAUDE.md rule 5). The Kaggle command line tool also has no command that turns a run's
output into a Dataset.

Done instead: the run `meva-site-a` (notebooks/kaggle/meva_site_a.py) writes the videos,
annotations, GPS logs, camera models, site model and `manifest.json` to its output, which Kaggle
keeps privately with the run. Later runs attach it directly with
`parallax kaggle run ... --kernels <owner>/meva-site-a`, exactly as they would attach a
Dataset. Only the manifest and the log come back to the laptop (`--download manifest`).

Open: if a standalone Dataset is wanted (for example to share it with teammates' accounts), open
the run's Output tab on kaggle.com and choose "New Dataset" once. Nothing else changes.

### MEVID gives no clip or time for its tracks

MEVID's annotation files (`track_*_info.txt`) give person, outfit and camera for each tracklet, but
not the clip or the time; its image names carry the same fields. So MEVID alone cannot say which
identity is where on a selected clip, which M1 needs for MTMC IDF1 on site A.

Done instead: the selection counts a clip as MEVID footage when it is in MEVID's own list of
supporting clips (`mevid-v1-video-URLS.txt`), and ranks cameras by their MEVID tracklets.
`configs/meva/site_a/mevid_cameras.json` records 146 MEVID identities on the 12 selected cameras
over all MEVID dates.

Open, to decide before M1: how to get per clip identity truth. Options:
1. Match MEVID image chips to the Kitware per frame person boxes (the KPF geom files of the same
   clips, in the Kaggle output) by box size and appearance, which links Kitware track ids to MEVID
   person ids. This needs the MEVID chips (30.5 GB train, 13 GB test), which should be read on
   Kaggle, never downloaded to the laptop.
2. Use the actor GPS logs with the camera models to tie Kitware tracks across cameras (part of P3).
3. Measure M1 on CHIRLA (site B) for MTMC IDF1, and on MEVID's own query and gallery protocol for
   clothing change, and use site A only for the platform demonstration.

### Site A cannot be calibrated yet

Module 2 calibration tunes its thresholds on pairs of tracklets whose true identity is known. The
site A cache has none: RF-DETR detections carry no identity, and MEVID gives no clip or time per
track (above). The first Kaggle replay (8 December 2026) stopped at calibration with zero labelled
pairs. Site A therefore runs on the calibration shipped with the CLIP-ReID appearance bundle until
one of the options above gives per clip identities; then `reid.site_calibration` returns to the site
file and `scripts/kaggle_site_replay.py` calibrates again.

### Large site files stay out of git

The coarse 3D site model (`mutc_coarse.ply`, about 83 MB) and the aerial base layer used as the
site map (`base_layer.tif`, about 61 MB) are too large for the repository. They are in the Kaggle
output under `site_model/`. Resolved for the 3D view on 10 December 2026: `scripts/meva/site_mesh.py`
runs as the Kaggle kernel `site-mesh-meva-a`, checks the model against the KRTD cameras (all six stand
0.8 to 12.7 m above the mesh surface below them, so the frames agree), cuts it to 120 m around the
cameras, applies the 180 degree frame rotation and reduces 3.2 million faces to 60,000 (a 1 MB GLB).
`--install` puts it at `data/meva_a/site_a_mesh.glb` (not in git), named by `spatial.site_mesh`. The
aerial base layer is not used yet.

### Other limits of the public data

- Activity labels and GPS logs exist for the March 2018 session only, so site A is March only.
- GPS logger ids are not linked to MEVID person ids; within the March session one person kept one
  logger.
- KRTD camera models exist for 6 of the 12 selected cameras (G339, G340, G341, G424, G505, G506).
  P3's ground plane projection works on those six.

### Site time zones that are not known

Every site file now declares the time zone its recording times are written in (default
`Asia/Karachi`). MEVA site A is recorded at UTC minus four hours (Kitware's KRTD and GPS notes). The
CHIRLA site file is left on the default because its zone is not stated in the dataset release; until
it is confirmed, CHIRLA wall clock readings (days, hours) may be off by a fixed amount, which does not
affect Re-ID or MTMC scores but does affect any time of day statistic. The site A store in PostgreSQL
was built before this rule with times read on a Pakistan laptop clock and must be reset and replayed.
