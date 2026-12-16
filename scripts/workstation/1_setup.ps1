# Step 1 on the lab GPU workstation: Python environment, GPU packages, frontend build, checks.
# Run from the repository root:   powershell -ExecutionPolicy Bypass -File scripts\workstation\1_setup.ps1
# Safe to run again; it only installs what is missing and repeats the checks.

$ErrorActionPreference = "Stop"
Set-Location (Resolve-Path "$PSScriptRoot\..\..")

function Step($m) { Write-Host "`n== $m" -ForegroundColor Cyan }
function Fail($m) { Write-Host "STOP: $m" -ForegroundColor Red; exit 1 }

Step "GPU and driver"
try { nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv } catch { Fail "nvidia-smi not found. Install the NVIDIA driver first." }

Step "Python 3.11 virtual environment"
if (-not (Test-Path ".venv\Scripts\python.exe")) {
    try { py -3.11 -m venv .venv } catch { Fail "Python 3.11 not found. Install it from python.org, then run this again." }
}
$py = ".venv\Scripts\python.exe"
& $py -m pip install --upgrade pip wheel | Out-Null

Step "PyTorch with CUDA 12.8 (RF-DETR runs on it)"
& $py -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128

Step "Parallax with the serve, perception, alerts and train extras"
& $py -m pip install -e ".[serve,perception,alerts,train,dev]"

Step "ONNX Runtime: keep only the GPU build"
# The serve extra installs the CPU build and the perception extra the GPU build. Both own the same
# module name, and the CPU one wins, which silently runs the CLIP-ReID bundle and RTMPose on the CPU.
& $py -m pip uninstall -y onnxruntime | Out-Null
& $py -m pip install --force-reinstall --no-deps "onnxruntime-gpu>=1.21,<1.27"

Step "Check that the GPU is visible to PyTorch and to ONNX Runtime"
& $py -c @"
import torch, onnxruntime as ort
try: ort.preload_dlls()   # uses the CUDA and cuDNN libraries that ship with PyTorch
except Exception: pass
p = ort.get_available_providers()
print('torch cuda:', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else '')
print('onnxruntime providers:', p)
assert torch.cuda.is_available(), 'PyTorch cannot see the GPU'
assert 'CUDAExecutionProvider' in p, 'ONNX Runtime has no CUDA provider'
print('GPU OK')
"@
if ($LASTEXITCODE -ne 0) { Fail "GPU check failed (see the message above and docs\WORKSTATION_SHIFT.md, Troubleshooting)." }

Step "Files that git does not carry"
$need = @(
  "artifacts\registry.json", "artifacts\reid\appearance", "artifacts\search",
  "models\qwen3-4b\Qwen3-4B-Q4_K_M.gguf",
  "models\qwen3-vl-2b\Qwen3-VL-2B-Instruct-Q8_0.gguf",
  "models\qwen3-vl-2b\mmproj-Qwen3-VL-2B-Instruct-Q8_0.gguf",
  "configs\sites\campus_gpu.yaml",
  "configs\timetable\seecs_fall2026.csv", "configs\timetable\seecs_rooms_live.csv",
  "data\Footage")
$missing = $need | Where-Object { -not (Test-Path $_) }
if ($missing) { Write-Host "Missing (copy them from the laptop, docs\WORKSTATION_SHIFT.md step 1):" -ForegroundColor Yellow; $missing | ForEach-Object { "  $_" } }
else { Write-Host "All copied files present." -ForegroundColor Green }

Step "Frontend build"
if (Get-Command npm -ErrorAction SilentlyContinue) {
    Push-Location frontend; npm ci; npm run build; Pop-Location
} else { Write-Host "Node.js not found. Install Node 22 LTS, then run this again." -ForegroundColor Yellow }

Step "Environment report"
& $py scripts\check_env.py

Step "Tests (quick check that the copy is sound)"
& $py -m pytest -q -x
Write-Host "`nSetup finished. Next: scripts\workstation\2_models.ps1" -ForegroundColor Green
