# Ground truth assignments v1

Drawn on 5 December 2026 with seed 20261204:

```
python scripts/gt/schedule.py --heldout-room CR5 --test-week 2026-W41 --val-week 2000-W01 \
    --timetable configs/timetable/seecs_offerings_fall2026.csv
```

## Scope

- Classrooms CR1 to CR4 give training data; CR5 is held out and is test only. CR6 and CR7 are dropped.
- Entrances F08 and F09 and the ground floor corridor F10 are included.
- Train: 17 to 30 September (two weeks). Test: 8 to 14 October for classrooms, 27 to 30 October for corridors (no corridor footage exists for 8 to 14 October). There is no separate validation week; `--val-week 2000-W01` switches it off, and validation is drawn from the training days later.
- Recorder dropouts: classroom footage from the afternoon of 22 September to 25 September loses most frames (a 30 second window often holds 2 to 6 seconds of video). Those stretches were probed every 5 minutes and removed from the usable footage before drawing (`docs/gt/gap_probes_sep22_26.csv`). Every item below then passed a packet-level continuity check (`docs/gt/schedule_v1_check.csv`).

## Totals

| Split | Sessions | Dense clips | Trajectory clips |
| --- | --- | --- | --- |
| train | 7 | 43 | 15 |
| test | 11 | 32 | 3 |

Eleven dense clips are labelled a second time, blind, by a different person (items X001 to X011). Do not open the other copy.

## How to work through your list

1. Sessions first. Each session is a whole class watched from the source files at the offsets in `runs/gt/clips/<item>.json`; log entries, exits and the 2 minute checks in the session log template.
2. Then dense clips (`runs/gt/clips/<item>.mp4`), all labels, in CVAT project `gt-blind`.
3. Then trajectory clips. The clips of one window share a recorded time on different cameras; do the anchor check first.
4. Double copies last.

## Furqan: 41 items (25 dense, 4 double, 6 session, 6 trajectory)

| Item | Type | Camera | Room | Date | Start | End | Course | Split | Note |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| S001 | session | F04 | CR4 | 2026-09-17 | 10:00:00 | 11:50:00 | CS-1XX | train |  |
| S002 | session | F05 | CR5 | 2026-09-17 | 14:00:00 | 14:50:00 | CS-1XX | test |  |
| S006 | session | F03 | CR3 | 2026-09-29 | 11:00:00 | 11:50:00 | MATH-101 | train |  |
| S011 | session | F01 | CR1 | 2026-10-08 | 10:00:00 | 10:50:00 | MATH-101 | test | per person checks |
| S013 | session | F02 | CR2 | 2026-10-09 | 12:00:00 | 12:50:00 | MATH-125 | test |  |
| S015 | session | F04 | CR4 | 2026-10-12 | 15:00:00 | 15:50:00 | MATH-101 | test |  |
| D002 | dense | F04 | CR4 | 2026-09-17 | 10:01:06 | 10:01:36 | CS-1XX | train | inside CR4_20260917_1000 |
| D004 | dense | F05 | CR5 | 2026-09-17 | 14:33:21 | 14:33:51 | CS-1XX | test | inside CR5_20260917_1400 |
| D005 | dense | F03 | CR3 | 2026-09-18 | 09:21:03 | 09:21:33 | CS-110 | train | inside CR3_20260918_0900 |
| D007 | dense | F05 | CR5 | 2026-09-18 | 15:55:00 | 15:55:30 | PHY-102 | test | inside CR5_20260918_1520 |
| D050 | dense | F09 | - | 2026-09-21 | 10:26:49 | 10:27:19 | - | train | inside F09_20260921_1026 |
| D051 | dense | F08 | - | 2026-09-21 | 12:42:37 | 12:43:07 | - | train | inside F08_20260921_1242 |
| D011 | dense | F03 | CR3 | 2026-09-22 | 11:08:06 | 11:08:36 | MATH-101 | train | targeted low light; inside CR3_20260922_1100 |
| D053 | dense | F10 | - | 2026-09-22 | 14:41:44 | 14:42:14 | - | train | inside F10_20260922_1441 |
| D055 | dense | F10 | - | 2026-09-23 | 11:48:30 | 11:49:00 | - | train | inside F10_20260923_1148 |
| D014 | dense | F02 | CR2 | 2026-09-23 | 14:14:27 | 14:14:57 | HU-202 | train | targeted low light; inside CR2_20260923_1400 |
| D056 | dense | F09 | - | 2026-09-23 | 15:19:33 | 15:20:03 | - | train | inside F09_20260923_1519 |
| D017 | dense | F04 | CR4 | 2026-09-25 | 09:15:58 | 09:16:28 | MATH-101 | train | targeted low light; inside CR4_20260925_0900 |
| D059 | dense | F08 | - | 2026-09-25 | 10:50:38 | 10:51:08 | - | train | inside F08_20260925_1050 |
| D020 | dense | F04 | CR4 | 2026-09-28 | 12:00:28 | 12:00:58 | CS-1XX | train | inside CR4_20260928_1100 |
| D062 | dense | F08 | - | 2026-09-28 | 12:50:05 | 12:50:35 | - | train | targeted changeover; inside F08_20260928_1250 |
| D023 | dense | F03 | CR3 | 2026-09-29 | 11:20:23 | 11:20:53 | MATH-101 | train | inside CR3_20260929_1100 |
| D065 | dense | F09 | - | 2026-09-29 | 16:36:37 | 16:37:07 | - | train | inside F09_20260929_1636 |
| D031 | dense | F01 | CR1 | 2026-10-08 | 10:24:17 | 10:24:47 | MATH-101 | test | inside CR1_20261008_1000 |
| D032 | dense | F03 | CR3 | 2026-10-08 | 10:29:33 | 10:30:03 | CS-1XX | test | targeted low light; inside CR3_20261008_1000 |
| D033 | dense | F01 | CR1 | 2026-10-09 | 10:40:22 | 10:40:52 | CS-117 | test | targeted low light; inside CR1_20261009_0900 |
| D035 | dense | F02 | CR2 | 2026-10-09 | 12:47:56 | 12:48:26 | MATH-125 | test | inside CR2_20261009_1200 |
| D038 | dense | F04 | CR4 | 2026-10-12 | 15:46:59 | 15:47:29 | MATH-101 | test | inside CR4_20261012_1500 |
| D040 | dense | F01 | CR1 | 2026-10-13 | 12:04:40 | 12:05:10 | MATH-125 | test | targeted low light; inside CR1_20261013_1200 |
| D070 | dense | F08 | - | 2026-10-28 | 09:26:17 | 09:26:47 | - | test | inside F08_20261028_0926 |
| D071 | dense | F10 | - | 2026-10-28 | 15:04:10 | 15:04:40 | - | test | inside F10_20261028_1504 |
| T007 | trajectory | F08 | - | 2026-09-21 | 10:54:45 | 10:55:15 | - | train | trajectory |
| T008 | trajectory | F09 | - | 2026-09-21 | 10:54:45 | 10:55:15 | - | train | trajectory |
| T009 | trajectory | F10 | - | 2026-09-21 | 10:54:45 | 10:55:15 | - | train | trajectory |
| T013 | trajectory | F08 | - | 2026-09-30 | 14:54:45 | 14:55:15 | - | train | trajectory |
| T014 | trajectory | F09 | - | 2026-09-30 | 14:54:45 | 14:55:15 | - | train | trajectory |
| T015 | trajectory | F10 | - | 2026-09-30 | 14:54:45 | 14:55:15 | - | train | trajectory |
| X002 | double | F01 | CR1 | 2026-09-21 | 11:25:41 | 11:26:11 | CS-1XX | train | blind copy of D009 |
| X008 | double | F09 | - | 2026-09-25 | 12:12:54 | 12:13:24 | - | train | blind copy of D060 |
| X010 | double | F08 | - | 2026-09-30 | 13:39:45 | 13:40:15 | - | train | blind copy of D066 |
| X004 | double | F04 | CR4 | 2026-10-09 | 12:38:00 | 12:38:30 | CS-110 | test | blind copy of D034 |

## Sana: 41 items (25 dense, 4 double, 6 session, 6 trajectory)

| Item | Type | Camera | Room | Date | Start | End | Course | Split | Note |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| S003 | session | F02 | CR2 | 2026-09-18 | 10:00:00 | 11:50:00 | CS-110 | train |  |
| S005 | session | F03 | CR3 | 2026-09-28 | 12:00:00 | 12:50:00 | HU-114 | train | per person checks |
| S009 | session | F05 | CR5 | 2026-09-30 | 14:00:00 | 15:50:00 | CS-108 | test |  |
| S014 | session | F04 | CR4 | 2026-10-12 | 09:00:00 | 09:50:00 | MATH-101 | test |  |
| S016 | session | F05 | CR5 | 2026-10-13 | 10:00:00 | 10:50:00 | CS-251 | test | per person checks |
| S017 | session | F03 | CR3 | 2026-10-14 | 11:00:00 | 11:50:00 | CS-1XX | test |  |
| D001 | dense | F01 | CR1 | 2026-09-17 | 09:30:06 | 09:30:36 | MATH-125 | train | inside CR1_20260917_0900 |
| D047 | dense | F09 | - | 2026-09-17 | 09:51:37 | 09:52:07 | - | train | inside F09_20260917_0951 |
| D049 | dense | F09 | - | 2026-09-18 | 09:55:57 | 09:56:27 | - | train | targeted changeover; inside F09_20260918_0955 |
| D006 | dense | F02 | CR2 | 2026-09-18 | 10:01:50 | 10:02:20 | CS-110 | train | inside CR2_20260918_1000 |
| D010 | dense | F05 | CR5 | 2026-09-21 | 14:01:08 | 14:01:38 | HU-131 | test | inside CR5_20260921_1400 |
| D013 | dense | F02 | CR2 | 2026-09-22 | 15:44:49 | 15:45:19 | MGT-271 | train | inside CR2_20260922_1500 |
| D054 | dense | F08 | - | 2026-09-22 | 16:55:10 | 16:55:40 | - | train | inside F08_20260922_1655 |
| D015 | dense | F01 | CR1 | 2026-09-23 | 14:17:16 | 14:17:46 | CS-1XX | train | inside CR1_20260923_1400 |
| D057 | dense | F10 | - | 2026-09-24 | 12:50:16 | 12:50:46 | - | train | targeted changeover; inside F10_20260924_1250 |
| D018 | dense | F05 | CR5 | 2026-09-25 | 12:02:06 | 12:02:36 | EE-111 | test | inside CR5_20260925_1200 |
| D060 | dense | F09 | - | 2026-09-25 | 12:12:54 | 12:13:24 | - | train | inside F09_20260925_1212 |
| D021 | dense | F03 | CR3 | 2026-09-28 | 12:33:17 | 12:33:47 | HU-114 | train | inside CR3_20260928_1200 |
| D061 | dense | F10 | - | 2026-09-28 | 12:35:00 | 12:35:30 | - | train | inside F10_20260928_1235 |
| D024 | dense | F05 | CR5 | 2026-09-29 | 12:10:36 | 12:11:06 | CS-333 | test | inside CR5_20260929_1200 |
| D066 | dense | F08 | - | 2026-09-30 | 13:39:45 | 13:40:15 | - | train | inside F08_20260930_1339 |
| D028 | dense | F05 | CR5 | 2026-09-30 | 15:38:24 | 15:38:54 | CS-108 | test | inside CR5_20260930_1400 |
| D030 | dense | F01 | CR1 | 2026-10-08 | 09:24:03 | 09:24:33 | MATH-125 | test | inside CR1_20261008_0900 |
| D036 | dense | F04 | CR4 | 2026-10-12 | 09:12:31 | 09:13:01 | MATH-101 | test | inside CR4_20261012_0900 |
| D037 | dense | F04 | CR4 | 2026-10-12 | 14:20:32 | 14:21:02 | CS-1XX | test | inside CR4_20261012_1400 |
| D039 | dense | F05 | CR5 | 2026-10-13 | 10:03:04 | 10:03:34 | CS-251 | test | inside CR5_20261013_1000 |
| D043 | dense | F03 | CR3 | 2026-10-14 | 11:23:49 | 11:24:19 | CS-1XX | test | inside CR3_20261014_1100 |
| D044 | dense | F03 | CR3 | 2026-10-14 | 14:18:30 | 14:19:00 | CS-251 | test | inside CR3_20261014_1400 |
| D069 | dense | F09 | - | 2026-10-27 | 15:54:58 | 15:55:28 | - | test | inside F09_20261027_1554 |
| D072 | dense | F10 | - | 2026-10-29 | 10:15:23 | 10:15:53 | - | test | inside F10_20261029_1015 |
| D075 | dense | F08 | - | 2026-10-30 | 15:18:12 | 15:18:42 | - | test | targeted changeover; inside F08_20261030_1518 |
| T010 | trajectory | F08 | - | 2026-09-23 | 10:54:45 | 10:55:15 | - | train | trajectory |
| T011 | trajectory | F09 | - | 2026-09-23 | 10:54:45 | 10:55:15 | - | train | trajectory |
| T012 | trajectory | F10 | - | 2026-09-23 | 10:54:45 | 10:55:15 | - | train | trajectory |
| T016 | trajectory | F08 | - | 2026-10-28 | 13:59:45 | 14:00:15 | - | test | trajectory |
| T017 | trajectory | F09 | - | 2026-10-28 | 13:59:45 | 14:00:15 | - | test | trajectory |
| T018 | trajectory | F10 | - | 2026-10-28 | 13:59:45 | 14:00:15 | - | test | trajectory |
| X001 | double | F05 | CR5 | 2026-09-17 | 14:33:21 | 14:33:51 | CS-1XX | test | blind copy of D004 |
| X007 | double | F10 | - | 2026-09-18 | 09:11:17 | 09:11:47 | - | train | blind copy of D048 |
| X009 | double | F08 | - | 2026-09-28 | 12:50:05 | 12:50:35 | - | train | blind copy of D062; targeted changeover |
| X011 | double | F10 | - | 2026-10-28 | 15:04:10 | 15:04:40 | - | test | blind copy of D071 |

## Tamkeen: 40 items (25 dense, 3 double, 6 session, 6 trajectory)

| Item | Type | Camera | Room | Date | Start | End | Course | Split | Note |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| S004 | session | F01 | CR1 | 2026-09-21 | 11:00:00 | 11:50:00 | CS-1XX | train |  |
| S007 | session | F03 | CR3 | 2026-09-29 | 14:00:00 | 15:50:00 | HU-107 | train |  |
| S008 | session | F02 | CR2 | 2026-09-30 | 14:00:00 | 14:50:00 | HU-202 | train | per person checks |
| S010 | session | F05 | CR5 | 2026-10-08 | 09:00:00 | 09:50:00 | MATH-101 | test |  |
| S012 | session | F04 | CR4 | 2026-10-09 | 11:00:00 | 12:50:00 | CS-110 | test | per person checks |
| S018 | session | F01 | CR1 | 2026-10-14 | 14:00:00 | 14:50:00 | CS-1XX | test |  |
| D046 | dense | F08 | - | 2026-09-17 | 09:34:13 | 09:34:43 | - | train | inside F08_20260917_0934 |
| D003 | dense | F01 | CR1 | 2026-09-17 | 11:43:32 | 11:44:02 | CS-1XX | train | targeted low light; inside CR1_20260917_1100 |
| D048 | dense | F10 | - | 2026-09-18 | 09:11:17 | 09:11:47 | - | train | inside F10_20260918_0911 |
| D008 | dense | F02 | CR2 | 2026-09-21 | 10:08:41 | 10:09:11 | HU-202 | train | inside CR2_20260921_1000 |
| D009 | dense | F01 | CR1 | 2026-09-21 | 11:25:41 | 11:26:11 | CS-1XX | train | inside CR1_20260921_1100 |
| D052 | dense | F09 | - | 2026-09-21 | 15:13:40 | 15:14:10 | - | train | inside F09_20260921_1513 |
| D012 | dense | F05 | CR5 | 2026-09-22 | 12:31:02 | 12:31:32 | CS-333 | test | inside CR5_20260922_1200 |
| D016 | dense | F03 | CR3 | 2026-09-24 | 11:43:13 | 11:43:43 | MATH-125 | train | inside CR3_20260924_1100 |
| D058 | dense | F08 | - | 2026-09-24 | 13:19:59 | 13:20:29 | - | train | inside F08_20260924_1319 |
| D019 | dense | F02 | CR2 | 2026-09-25 | 12:32:42 | 12:33:12 | MATH-125 | train | targeted low light; inside CR2_20260925_1200 |
| D022 | dense | F04 | CR4 | 2026-09-28 | 14:25:07 | 14:25:37 | CS-1XX | train | targeted low light; inside CR4_20260928_1400 |
| D063 | dense | F10 | - | 2026-09-28 | 16:19:04 | 16:19:34 | - | train | inside F10_20260928_1619 |
| D064 | dense | F10 | - | 2026-09-29 | 10:54:36 | 10:55:06 | - | train | targeted changeover; inside F10_20260929_1054 |
| D025 | dense | F03 | CR3 | 2026-09-29 | 15:04:13 | 15:04:43 | HU-107 | train | inside CR3_20260929_1400 |
| D026 | dense | F04 | CR4 | 2026-09-30 | 10:33:42 | 10:34:12 | MATH-125 | train | inside CR4_20260930_1000 |
| D027 | dense | F02 | CR2 | 2026-09-30 | 14:06:58 | 14:07:28 | HU-202 | train | inside CR2_20260930_1400 |
| D067 | dense | F09 | - | 2026-09-30 | 14:55:12 | 14:55:42 | - | train | targeted changeover; inside F09_20260930_1455 |
| D029 | dense | F05 | CR5 | 2026-10-08 | 09:13:24 | 09:13:54 | MATH-101 | test | inside CR5_20261008_0900 |
| D034 | dense | F04 | CR4 | 2026-10-09 | 12:38:00 | 12:38:30 | CS-110 | test | inside CR4_20261009_1100 |
| D041 | dense | F02 | CR2 | 2026-10-13 | 14:07:24 | 14:07:54 | CS-251 | test | inside CR2_20261013_1400 |
| D042 | dense | F02 | CR2 | 2026-10-14 | 09:43:57 | 09:44:27 | MATH-101 | test | inside CR2_20261014_0900 |
| D045 | dense | F01 | CR1 | 2026-10-14 | 14:38:16 | 14:38:46 | CS-1XX | test | inside CR1_20261014_1400 |
| D068 | dense | F08 | - | 2026-10-27 | 11:36:52 | 11:37:22 | - | test | inside F08_20261027_1136 |
| D073 | dense | F09 | - | 2026-10-29 | 10:15:34 | 10:16:04 | - | test | inside F09_20261029_1015 |
| D074 | dense | F10 | - | 2026-10-30 | 12:43:23 | 12:43:53 | - | test | inside F10_20261030_1243 |
| T001 | trajectory | F08 | - | 2026-09-17 | 12:49:45 | 12:50:15 | - | train | trajectory |
| T002 | trajectory | F09 | - | 2026-09-17 | 12:49:45 | 12:50:15 | - | train | trajectory |
| T003 | trajectory | F10 | - | 2026-09-17 | 12:49:45 | 12:50:15 | - | train | trajectory |
| T004 | trajectory | F08 | - | 2026-09-18 | 11:54:45 | 11:55:15 | - | train | trajectory |
| T005 | trajectory | F09 | - | 2026-09-18 | 11:54:45 | 11:55:15 | - | train | trajectory |
| T006 | trajectory | F10 | - | 2026-09-18 | 11:54:45 | 11:55:15 | - | train | trajectory |
| X003 | double | F02 | CR2 | 2026-09-23 | 14:14:27 | 14:14:57 | HU-202 | train | blind copy of D014; targeted low light |
| X005 | double | F05 | CR5 | 2026-10-13 | 10:03:04 | 10:03:34 | CS-251 | test | blind copy of D039 |
| X006 | double | F03 | CR3 | 2026-10-14 | 14:18:30 | 14:19:00 | CS-251 | test | blind copy of D044 |
