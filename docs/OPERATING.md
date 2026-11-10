# Operating Parallax

This is the runbook for running the prototype, adding models, and retraining. Commands are for
PowerShell on Windows from the repository root, with the virtual environment in `.venv`.

## 1. One-time setup

You need Python 3.11 or newer, Node 22 and Git. FFmpeg is optional.

```powershell
python -m venv .venv
.\.venv\Scripts\pip install -e ".[serve,dev,train]"
cd frontend; npm install; npm run build; npm test; cd ..
copy .env.example .env      # optional, see below
.\.venv\Scripts\python -m pytest -q
```

- The reasoning agent is a local Qwen3 model behind an OpenAI-compatible server on the lab
  workstation (for example `ollama serve` with `qwen3:8b`, or vLLM). Set `agent.provider:
  openai_compatible` and `agent.base_url` in the site file. On public-data sites only
  (`data_class: public`), `.env` may hold `GROQ_API_KEYS` (comma separated free-tier keys; the
  agent rotates them, rests a rate-limited key and drops a rejected one) for the hosted-model
  experiment. A campus site refuses hosted providers whatever keys are set. `.env` is
  git-ignored; never commit it.
- On the workstation that holds campus footage, set `PARALLAX_FOOTAGE_ROOTS` to the footage
  folder (system environment variable) and deny write rights on it with `icacls`. Every
  Parallax command then refuses to write or delete there.
- Kaggle: save the API token from kaggle.com, Settings, API, Create New Token, in
  `C:\Users\<you>\.kaggle\`. Set `$env:PYTHONUTF8 = 1` in any shell that runs Kaggle commands
  (the Kaggle CLI otherwise fails on Windows with a charmap error). Parallax calls the Kaggle CLI
  as `python -m kaggle.cli`, so a moved virtual environment still works.
- Accounts for the review screen and the admin pages. The password is read from an environment
  variable so it never appears in the shell history:

  ```powershell
  $env:PARALLAX_NEW_PASSWORD = "a long passphrase"
  .\.venv\Scripts\parallax annotate add-user --pseudonym ann01 --roles annotator --site configs/sites/campus.yaml
  .\.venv\Scripts\parallax annotate add-user --pseudonym admin01 --roles admin --site configs/sites/campus.yaml
  Remove-Item Env:PARALLAX_NEW_PASSWORD
  ```

  Roles are operator, annotator, adjudicator and admin. Use pseudonyms, never real names.

## 2. Running the demo

Two sites are ready:

| Site | What it is | Length |
|---|---|---|
| `configs/sites/demo.yaml` | Synthetic 3 cameras over 2 days, with ground truth | about 1.5 minutes |
| `configs/sites/campus.yaml` | CHIRLA office cameras cam01 to cam03 over 3 days, plus the CUHK Avenue walkway as cam04 | about 2.3 hours of footage |

```powershell
.\.venv\Scripts\parallax serve --site configs/sites/campus.yaml     # open http://localhost:8000
.\.venv\Scripts\parallax serve --site configs/sites/campus.yaml --speed 4   # faster playback
```

The campus site replays perception and appearance embeddings that a Kaggle GPU computed once
(`perception.cache` in the site file), so the laptop only runs tracking, identity decisions,
the cascade and the agent. Without the cache, RTMPose and the appearance model run on the CPU at
several seconds per frame.

Headless check of the whole chain, with a printed summary and the evaluation suites:

```powershell
.\.venv\Scripts\parallax demo run --site configs/sites/campus.yaml
```

### What to look at in the web app

The left rail has six destinations, plus Review for annotators. The top bar holds the site, a
camera filter shared by the pages, the theme (parchment for day, midnight for night, ink for
slides) and the signed-in pseudonym.

- **Live**: camera tiles with a box and id on every person, and the alert queue. An id with a
  question mark is tentative; it becomes final when the person leaves the camera.
- **Cases**: the agent's investigation of each alert, every sentence citing evidence. "Watch
  clip" plays the footage with the tracked boxes and ids.
- **Search**: describe a person in words ("woman in a red jacket") on the first tab, or ask the
  agent a question about what is already in the store on the second.
- **People**: each identity with its sightings across cameras and days.
- **Activity**: the hash-chained event log.
- **Admin**: model registry, training results, evaluation, the annotation study dashboard (with
  the study table export) and system health, as tabs.
- **Review**: the annotation review screen, after signing in as an annotator. Press ? for the keys.

## 3. Models: import, check, make live

Every model arrives as a bundle zip (manifest, weights, calibration). The registry keeps every
version; one per component is production.

```powershell
.\.venv\Scripts\parallax bundle list
.\.venv\Scripts\parallax bundle import path\to\bundle.zip                # staged, not live
.\.venv\Scripts\parallax bundle import path\to\bundle.zip --promote      # staged, then gated
.\.venv\Scripts\parallax bundle promote reid appearance <version>        # run the gate, then promote
.\.venv\Scripts\parallax bundle promote anomaly fall <version> --force --note "why"   # override, logged
```

The gate runs the evaluation suites marked `gate: true` for that component (`configs/suites`) and
promotes only on a pass with no regression. A suite whose data is missing gives `no_evidence`,
and the version stays staged. `--force` skips the gate and writes the reason to the event log.

Current production versions:

| Component | Version | Evidence |
|---|---|---|
| anomaly/fall | 2026.10.06-214550, RTMPose fall model | Unseen Le2i rooms: precision 1.00, recall 0.65, 0 false alarms; campus 0 confirmed false alerts (forced, no fall suite yet) |
| search/text_image | 2026.10.06-204053, CLIP ViT-B/32 on RSTPReid | Gate passed: recall@1 0.4825, recall@10 0.8445 |
| reid/appearance | none promoted yet | 2026.10.06-060501 (Market-1501) and 2026.10.07-061608 (clothing change) staged |

## 4. Module 2 (identity): calibrate and tune

Each site is calibrated on its first recording day. Calibration replays that day's decisions
through the gallery for a grid of thresholds and keeps the best (a wrong id counts twice a
missing one), and picks whether per-camera normalisation helps.

```powershell
.\.venv\Scripts\parallax reid calibrate --site configs/sites/campus.yaml --days 1
```

Writes `runs/calibration/reid_campus.json`, which the site file points at. Re-run it after
changing the appearance model or the cache.

Fast experiments replay a cache through the real Re-ID module in about three minutes:

```powershell
.\.venv\Scripts\python scripts\module2\reid_lab.py run --cache runs\perception_cache\trained\campus_cache.pkl --site configs\sites\campus.yaml
.\.venv\Scripts\python scripts\module2\reid_lab.py run --cache <cache> --site <site> --set reid.max_tracklet_seconds=60
```

It prints IDF1, wrong id rate, cross-day consistency, and `live_label_accuracy` (the share of
person-frames showing the person's own id on screen, which is what an operator sees).

Cameras with overlapping views are declared in the site file, so one person may be seen on two of
them at once:

```yaml
reid:
  overlap_groups: [[cam01, cam02, cam03]]
```

## 5. Training on Kaggle from this laptop

The code reaches Kaggle as a wheel in the private dataset `tamkeensara/parallax-code`; training
commands publish it automatically (`--sync-code`, on by default).

```powershell
$env:PYTHONUTF8 = 1
.\.venv\Scripts\parallax train run --config configs/training/reid_clip.yaml --backend kaggle
.\.venv\Scripts\parallax train run --config configs/training/reid_clip_cc.yaml --backend kaggle   # clothing change
```

Kaggle allows two GPU sessions at a time; `scripts\kaggle_queue.py` retries a push until a slot
frees up.

Perception cache for a site (needed after a new appearance model):

```powershell
.\.venv\Scripts\python scripts\kaggle_perception_cache.py --site configs/sites/campus.yaml --slug tamkeensara/parallax-perception-cache-cc --appearance-kernel tamkeensara/parallax-reid-train-cc
```

Large downloads drop on a weak connection. Fetch any kernel output file with resume:

```powershell
.\.venv\Scripts\python scripts\kaggle_fetch.py tamkeensara/parallax-perception-cache-cc campus_cache.pkl runs\perception_cache\cc\campus_cache.pkl
```

Teammate notebooks end with an export cell that writes Parallax bundles:

| Notebook | Export cell | Produces |
|---|---|---|
| Module 1, parallax-v1 | `notebooks/kaggle/export_cell_module1_v1.py` | `bundle_anomaly_fall.zip`, `bundle_anomaly_aggression.zip` |
| Module 1, fall only | `notebooks/kaggle/parallax_m1_fall.ipynb` (built in) | `bundle_anomaly_fall.zip` |
| Module 3 | `notebooks/kaggle/export_cell_module3.py` | `bundle_search_text_image.zip` |

Attach `tamkeensara/parallax-code` to the notebook, paste the cell at the end, run it in the same
session, download the zips from the Output tab, then `parallax bundle import`.

## 6. Troubleshooting

| Symptom | Cause and fix |
|---|---|
| `pip install` fails to replace `parallax.exe` | The server is running; stop `parallax serve` first. |
| Kaggle CLI `charmap` error | `$env:PYTHONUTF8 = 1` |
| `IncompleteRead` or `Connection broken` on a download | Use `scripts\kaggle_fetch.py`, which resumes. |
| `Maximum batch GPU session count` | Two Kaggle GPU sessions are running; wait, or use `scripts\kaggle_queue.py`. |
| Agent answers come from the scripted planner | All Groq keys are resting or rejected; check `.env`. One key returns "Organization has been restricted" and is dropped automatically. |
| Promote says `no_evidence` | The gate suite's dataset is missing on disk; see the `fetch` line in the suite file. |
| Everyone shows "new?" for a long time | The site is not calibrated, or calibration came from another appearance model; re-run `parallax reid calibrate`. |
