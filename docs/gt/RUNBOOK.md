# Ground truth sprint runbook

The commands in the order they are run. Activate the environment first (`.\.venv\Scripts\activate`). The footage folder
is read only; give it once per terminal:

```powershell
$env:PARALLAX_FOOTAGE = "<footage folder>"
$env:PARALLAX_FOOTAGE_ROOTS = $env:PARALLAX_FOOTAGE
```

Every script refuses an output path inside that folder. Outputs go to `runs/gt/`, which git ignores.

## Once, before production

```powershell
# 1. CVAT: follow docs/gt/CVAT_HOSTING.md, then create gt-blind and the three accounts
python scripts/gt/setup_cvat.py --url http://<host>:8080 --create-users tamkeen,sana,furqan

# 2. Inventory (hours; safe to stop and run again, it resumes)
python scripts/gt/inventory.py --workers 4

# 3. Offering table with teachers (local file only)
python scripts/gt/offerings.py --workbook "data/Timetable/<workbook>.xlsx" --sample 10   # check the 10 rows by hand

# 4. Overlaps (camera links are in configs/sites/campus_camera_links.yaml)
python scripts/gt/overlaps.py

# 5. Schedule (the held out room is the team's choice)
python scripts/gt/schedule.py --heldout-room CR<n>

# 6. Clips, then check three by eye: the on screen clock at frame 0 matches on_screen_start in the JSON
python scripts/gt/cut_clips.py
```

Import the sheets in `docs/gt/templates/` into Google Sheets: tracker, session logs, and the identity registry tabs.
Fill the tracker from `runs/gt/schedule.csv` (item_id, type, assignee).

## For every finished item

```powershell
# Both CVAT formats (video holds boxes and tracks; images holds the scene and notable tags)
python scripts/gt/export_task.py --url http://<host>:8080 --credentials my_cvat.txt --task <item id> --out "<Drive>/exports"

# Crops for the identity curator, right away
python scripts/gt/export_crops.py --item <item id> --export "<Drive>/exports/<item id>/video.xml" --gallery "<Drive>/gallery"
```

## Rules that never bend

- The footage is the only copy: nothing is written, moved or deleted there.
- No model output is imported into `gt-blind` or shown to a person labelling that footage.
- Never hand edit the schedule; change a parameter and run it again with the same seed.
- Session items are watched from the source files named in `runs/gt/clips/<item>.json`.
