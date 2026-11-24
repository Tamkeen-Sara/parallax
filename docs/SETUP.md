# Set up Parallax on your laptop

This guide takes you from a fresh clone of the repository to a running Parallax in about 20 minutes, most of it waiting. You only need
the first five steps to start working. The later steps are optional and say what each one gives you.

## What you will have at the end

| After step | You can |
|---|---|
| 5 | Run the tests, use the demo in your browser and work on the code. No downloads, no keys, no accounts. |
| 7 | Also run the local AI models (the reasoning agent and the vision model). |
| 8 | Also use the real trained models and the real campus site. |
| 9 | Also train and evaluate on public datasets. |

## Before you start

Install these once:

1. Python 3.11 or newer, from python.org. On Windows, tick "Add Python to PATH" in the installer.
2. Git.
3. Node.js 22 (only if you want the web app in your browser, which the demo uses).
4. Docker Desktop (only for step 7).

## Step 1. Clone the repository

```bash
git clone <the repository address>
cd parallax
```

## Step 2. Run the setup script

```bash
python scripts/setup_dev.py
```

This one command creates a private Python environment in `.venv`, installs every package, creates your settings file
`.env`, makes the working folders, builds the web app and runs a quick self test. It takes 10 to 15 minutes the first time,
mostly downloading packages. It is safe to run again. Each step prints `ok` or `FAILED`, and if something fails it stops and shows the error.

No Node.js? Use `python scripts/setup_dev.py --skip-frontend`. You can still run the tests.

## Step 3. Activate the environment

Every new terminal needs this once:

```bash
# Windows PowerShell
.\.venv\Scripts\activate
# macOS or Linux
source .venv/bin/activate
```

## Step 4. Check what is ready

```bash
python scripts/check_env.py
```

It lists what is installed and what is missing, and says what each missing item would unlock. It never prints a secret.
At this point the first lines should say you can run the tests and the demo.

## Step 5. Run the demo

```bash
python scripts/run_demo.py
```

The first run is slow. It makes synthetic camera footage (about 1.5 minutes) and then calibrates the re-identification module,
so the page may not open for several minutes. Wait for the line that says the server is running, then open
http://localhost:8000 in your browser. Press Ctrl+C in the terminal to stop. In the demo, a scripted planner stands in for the reasoning agent and every case says so. Its output
is a demonstration and never a result.

To run all the tests (about 17 minutes, CPU only, no network):

```bash
python -m pytest -q
cd frontend && npm test && cd ..
```

## Step 6. Your settings file (optional)

`.env` was created from `.env.example` with empty values. Fill in only what you need, with your own keys:

| Key | Needed for |
|---|---|
| `HF_TOKEN` | downloading the CHIRLA dataset. Make a Hugging Face account, accept access to CHIRLA, and create a read token |
| `GROQ_API_KEYS`, `ANTHROPIC_API_KEY` | an optional hosted-model experiment on public data. Skip these |

For Kaggle, save your API token in `~/.kaggle/access_token`. Never share your keys and never commit `.env`.

## Step 7. The local AI models (optional)

```bash
python scripts/fetch_models.py                    # about 5 GB, resumes if interrupted
docker compose -f docker-compose.models.yml up -d vlm llm
```

On a laptop without a GPU these models are slow. They are meant for the lab workstation, so use them only when you need them.

## Step 8. Real models and the campus site (optional, from Tamkeen)

The trained model bundles, the campus site files and the timetable files are not in GitHub. Tamkeen sends you one folder.
Put it anywhere, then:

```bash
python scripts/share_pack.py unpack <the folder you were sent>
python scripts/check_env.py
```

The script checks every file's hash, writes only to places it is allowed to, installs the four model bundles and
promotes them. Then the check should show the bundles and campus files as present.

Tamkeen makes the folder with `python scripts/share_pack.py pack --out <folder>`, and adds `--with-footage` to include
the real campus clip. Send it through a private channel such as a shared drive or a USB stick.

## Step 9. Public datasets (optional)

Download only what your task needs. All of them go under `data/`, which git ignores.

```bash
python scripts/fetch_avenue.py                       # CUHK Avenue
python scripts/fetch_chirla.py --export-market       # CHIRLA, needs HF_TOKEN
```

Le2i, Market-1501 and RSTPReid are downloaded from Kaggle or their own pages. `docs/DATA.md` and `docs/TRAINING.md` give the
exact steps. The dataset licences forbid re-hosting, which is why they are not in GitHub.

## The rules you must keep

- Never commit footage, datasets, model weights, `.env`, keys, or the campus site and timetable files. They are git-ignored
  on purpose, and anything committed stays in the history forever, even in a private repository.
- By team decision, campus data may be on your personal laptop. It must never go to GitHub, Kaggle, Hugging Face or any
  cloud model. Training on campus data happens on the lab workstation only.
- No face recognition and no names. Use pseudonymous ids such as P17.

## When something goes wrong

| Problem | What to do |
|---|---|
| `python` is not found or too old | Install Python 3.11 or newer and open a new terminal |
| `FAILED` during the packages step | Read the last lines it printed. A network error means run the script again, it is safe to repeat |
| The browser page is empty | The web app is not built. Run `python scripts/setup_dev.py` again with Node.js installed |
| Port 8000 is busy | `python scripts/run_demo.py --port 8010` |
| `parallax` or `pytest` is not found | You forgot step 3. Activate the environment |
| A model download stopped halfway | Run `python scripts/fetch_models.py` again. It resumes where it stopped |
| `share_pack.py unpack` says hash mismatch | The folder was damaged in transfer. Ask for it to be sent again |

## Where to read next

`docs/PROJECT_GUIDE.md` explains the whole project from scratch. `docs/PROGRESS.md` says what is built and what is left.
`README.md` lists the commands. `CLAUDE.md` holds the fixed rules and decisions.
