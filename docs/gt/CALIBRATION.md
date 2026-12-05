# Calibration v1

Calibration comes before any real labelling. All three annotators label the same short clip separately, compare
the results, and fix the guide wherever they disagreed. Calibration labels never become ground truth.

## Clips

The clips are listed in `docs/gt/calibration_v1.csv`. Both passed the frame continuity check.

| Clip | Room (camera) | Date | Camera time | Class | Cut by | Purpose |
| --- | --- | --- | --- | --- | --- | --- |
| calib_01 | CR1 (F01) | Mon 17 Sep 2026 | 09:15:00 to 09:15:30 | 2K26-BSCS-A | Sana, with `cut_calib.py` | Round 1: find the disagreements |
| calib_02 | CR3 (F03) | Mon 21 Sep 2026 | 14:20:00 to 14:20:30 | 2K26-BEE-D, MATH-101 | `scripts/gt/cut_clips.py` into `runs/gt/calib/` | Round 2: measure agreement on unseen footage after the guide is fixed |

calib_02 is a full afternoon class with heavy occlusion in the back rows and several head coverings, so it tests
the hardest rules. It was checked against `schedule_v1.csv`: no scheduled item uses CR3 on 21 September.

calib_01 shares no frames with any scheduled item, but D001 (CR1, 17 September, 09:30:06, assigned to Sana) comes
from the same class 15 minutes later. Never copy boxes, IDs or attributes from a calibration task into D001 or any
other item.

## Procedure

1. Create a CVAT project `gt-calibration` with the same label setup as `gt-blind` (`configs/annotation/cvat/gt_v0_2.json`).
2. For each clip make three tasks, one per person: `calib_01_tamkeen`, `calib_01_sana`, `calib_01_furqan`, and the same for calib_02.
3. Round 1: everyone labels calib_01 alone, without talking or looking at the others' tasks. Label only what is visible in the 30 seconds.
4. Compare the three versions. For every difference, agree on one rule and add it to `ANNOTATOR_GUIDE.md` with an example frame.
5. Round 2: everyone labels calib_02 alone with the updated guide. Its agreement score is the one we report.
6. If round 2 shows new kinds of disagreement, fix the guide again and use one more unseen 30 second clip from CR2 or CR4, checked against the schedule the same way.
7. Only after this do the real assignments in `ASSIGNMENTS_v1.md` start. If a label option changes during calibration, update `gt_v0_2.json` in both CVAT projects before any real item is labelled.
