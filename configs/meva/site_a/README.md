# MEVA site A truth files

Written by `scripts/meva/convert.py` from `configs/meva/site_a_selection.json` and the public MEVA
metadata. Licence: "Multiview Extended Video with Activities" (MEVA) dataset by Kitware Inc. and IARPA, CC BY 4.0 (http://creativecommons.org/licenses/by/4.0/). MEVID annotations are derived from MEVA under the same licence.

The videos, the per frame boxes (KPF geom files), the coarse 3D site model and the aerial base
layer are too large for git; they are in the Kaggle run output `parallax-meva-site-a` (see its
`manifest.json`).

| File | Contents |
| --- | --- |
| `cameras.json` | Each camera: indoor or outdoor view per day, MEVA camera set (cameras of one set overlap), camera model, clip count, MEVID tracklets |
| `camera_models/` | KRTD camera models (intrinsics K, rotation R, translation T, distortion D) |
| `activities.jsonl` | Kitware evaluation level activities: clip, camera, activity, start and end frame, actor track ids |
| `gps.jsonl.gz` | Actor GPS points: five minute slot, logger id, UTC time, latitude, longitude, elevation. Video file names are local time, UTC-4 |
| `mevid_cameras.json` | MEVID identities and tracklets per selected camera, over all MEVID dates |

Counts: cameras 12, clips 145, camera models 7, activities 4602, activity kinds 33, gps points 86329, gps loggers 104, mevid identities 146.
