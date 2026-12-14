# Moving Parallax to the lab GPU workstation and running it on campus footage

Goal for the mid defence: the whole platform runs on real campus footage on the lab machine.
Perception, ids, anomalies, agent cases, search, activity log, insights and automatic labels all
come out of the pipeline with no person in the loop. JEPA is a separate track and is not part of
this shift.

Three scripts do the work, in order:

| Script | What it does | Time |
| --- | --- | --- |
| `scripts\workstation\1_setup.ps1` | Python environment, CUDA PyTorch, GPU ONNX Runtime, frontend build, checks, tests | 20 to 40 min |
| `scripts\workstation\2_models.ps1` | Starts the reasoning model (8082) and vision model (8081) on the GPU, waits until both answer | 5 to 10 min |
| `scripts\workstation\3_campus.ps1` | Plan, automatic labelling run, then the web app on the campus site | depends on video length; the plan prints it |

## 1. Copy what git does not carry

`git clone` brings the code only. These are gitignored and must be copied from the laptop
(`D:\parallax\parallax`) to the same relative paths on the workstation, by USB drive or a shared folder.
Never through a cloud service: the footage and the campus site file must not leave the lab network.

| Path | Size | Why |
| --- | --- | --- |
| `artifacts\` (whole folder, with `registry.json`) | 3.2 GB | trained bundles: CLIP-ReID, attributes, text search, fall model |
| `models\qwen3-4b\`, `models\qwen3-vl-2b\` | 5.2 GB | the local reasoning and vision models |
| `data\Footage\` | 1 GB now, more as videos are added | campus footage; kept read only |
| `configs\sites\campus_gpu.yaml` (and the other `campus_real*.yaml`) | small | site files with real file names |
| `configs\timetable\seecs_*` | small | timetable and rooms for the campus site |
| `.env` | small | only if Firebase is set up; no keys are needed for campus runs |

The code itself: `git clone` the repository and `git checkout feat/phase-a`, or copy the folder.
If you copy the folder, leave out `.venv`, `build`, `dist` and `frontend\node_modules`, which are
rebuilt for this machine.

## 2. Install the prerequisites (once)

- NVIDIA driver (check: `nvidia-smi`)
- Python 3.11 from python.org (the `py` launcher must find it)
- Node.js 22 LTS
- Docker Desktop with the WSL 2 backend. GPU check:
  `docker run --rm --gpus all nvidia/cuda:12.4.1-base-ubuntu22.04 nvidia-smi`
- Git

## 3. Run the three scripts

From the repository root in PowerShell:

```powershell
powershell -ExecutionPolicy Bypass -File scripts\workstation\1_setup.ps1
powershell -ExecutionPolicy Bypass -File scripts\workstation\2_models.ps1
powershell -ExecutionPolicy Bypass -File scripts\workstation\3_campus.ps1 -Video "<path to the video>" -StartTime <yyyy-mm-ddThh:mm:ss> -StartS 0 -EndS 600   # first ten minutes
```

Do the ten-minute run first. When it finishes and the web app looks right, run the whole video
(the same command without `-StartS` and `-EndS`). A stopped run resumes from the last finished window.

## 4. Choose the sampling rate

`campus_gpu.yaml` starts at `sample_fps: 2` with pose on. `3_campus.ps1 -Video "<path to the video>" -PlanOnly` prints the
measured rate on this GPU. If the plan says one minute of video takes well under one minute,
raise `sample_fps` to 5, which is the rate the plan budgets for. A classroom with 50 people and
3x2 slicing is the heaviest case, so measure it rather than assume it.

## 5. Check the clock before reporting any time

The start time is read from the file name, and the recorder clock is not trusted. Open the video,
read the on-screen clock at frame 0 and compare it with `start_time` in the site file. If they differ,
add `clock_offset_s: <seconds>` to that camera. The timetable join (teacher, section) depends on it.

## 6. Smoke checks in the web app (http://localhost:8000)

- [ ] Live wall shows boxes, track ids and person ids (P1, P2, ...) on the campus video
- [ ] The same person keeps the same id across the video
- [ ] Restart the server (Ctrl+C, run step d again with `-SkipLabelling`); ids persist
- [ ] Alerts appear and open to their evidence frame
- [ ] An agent case closes with a verdict from qwen3-4b, every sentence cites evidence,
      and `parallax case replay <case id> --site configs\sites\campus_gpu.yaml` gives the same verdict
- [ ] `parallax log verify --site configs\sites\campus_gpu.yaml` reports an intact chain
- [ ] Search: a text query ("person in black abaya") returns crops grouped by person id
- [ ] Activity log and insights pages fill from this run, with the timetable section names
- [ ] Annotation pages show the review queue from the labelling run; anomaly labels say "proposed"
- [ ] No page shows a stand-in or an empty value (`python scripts\ui_audit.py` if time allows)

## 7. What to report from this run

No ground truth exists yet, so keep two kinds of number apart:

- System behaviour, on all campus footage: frames per second, latency per frame, alerts per camera
  hour, abstention rate, how many ids are created per real person (by eye on a sample), agent
  evidential soundness and replay. Soundness and replay need no labels.
- Accuracy, only on the 2 to 3 manually annotated videos: detection, IDF1 and pipeline against
  manual agreement. State the number of videos with every figure.

Machine labels stay machine labels. They are not ground truth and are not used for training (GT
decision 56).

## Troubleshooting

- **ONNX Runtime has no CUDA provider.** Both `onnxruntime` and `onnxruntime-gpu` were installed;
  step 1 removes the CPU one. If it still fails, CUDA 12 or cuDNN 9 libraries are missing:
  `ort.preload_dlls()` borrows them from PyTorch, which needs onnxruntime-gpu 1.21 or later.
- **ReadTimeout from the agent** (the laptop run of 12 December died this way): the reasoning
  server on 8082 is not running or too slow. Run `2_models.ps1` and check
  `docker compose -f docker-compose.models.gpu.yml logs llm`.
- **Docker cannot see the GPU.** Use Ollama for Windows instead: `ollama serve`, import the two GGUF
  files with a Modelfile, and change `agent.base_url` to `http://localhost:11434/v1` and the
  `--vlm-base-url` in `3_campus.ps1` to the same, with the Ollama model names.
- **GPU out of memory.** Lower `sample_fps`, use `rfdetr_size: small`, or start only the `llm`
  service and pass no vision server (labelling then skips the description and attribute tasks
  and says so in its manifest).
- **"Stopped: ... footage"**: an output path points inside `data\Footage`. Outputs go under `runs\`.

## Housekeeping before you commit anything from the workstation

The laptop copy shows 718 modified files that differ only in line endings (CRLF). Before the next
commit, run `git add --renormalize .` once and commit that alone, so real changes are not buried.
