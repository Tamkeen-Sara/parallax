# Step 3: run the whole platform on one campus video, then open the web app.
#   powershell -ExecutionPolicy Bypass -File scripts\workstation\3_campus.ps1 -Video <path> -StartTime <yyyy-mm-ddThh:mm:ss>
#   ... -PlanOnly                     print the time and disk estimate and stop
#   ... -StartS 0 -EndS 600           only the first ten minutes (a good first test)
#   ... -SkipLabelling                go straight to the live web app
#
# The video and its start time are always given by the caller, because the names of campus
# recordings are never written in this repository. The start time is needed for the labelling run.
#
# What it does:
#   a. plan: measured time estimate and disk check
#   b. labelling: parallax campus run (perception, Module 2 ids, anomaly cascade, Event Records,
#      proposers and judges, review queue), resumable, in windows
#   c. points the live wall at the machine descriptions of this run
#   d. parallax serve on the campus site: live wall, alerts, agent cases, search, activity, insights

param(
  [string]$Site = "configs\sites\campus_gpu.yaml",
  [Parameter(Mandatory = $true)][string]$Video,
  [string]$CameraId = "cr01",
  [string]$StartTime = "",
  [double]$StartS = 0,
  [double]$EndS = -1,
  [string]$Out = "runs\campus_gpu_label",
  [switch]$PlanOnly,
  [switch]$SkipLabelling,
  [int]$Port = 8000
)
$ErrorActionPreference = "Stop"
Set-Location (Resolve-Path "$PSScriptRoot\..\..")
$px = ".venv\Scripts\parallax.exe"

# The footage folder is read only for every Parallax command.
$env:PARALLAX_FOOTAGE = (Resolve-Path "data\Footage").Path
$env:PARALLAX_FOOTAGE_ROOTS = $env:PARALLAX_FOOTAGE

if (-not (Test-Path -LiteralPath $Video)) { Write-Host "STOP: video not found: $Video" -ForegroundColor Red; exit 1 }
if (-not $PlanOnly -and -not $SkipLabelling -and -not $StartTime) { Write-Host "STOP: give the start of the recording with -StartTime yyyy-mm-ddThh:mm:ss" -ForegroundColor Red; exit 1 }
foreach ($p in 8081, 8082) {
  try { Invoke-RestMethod "http://localhost:$p/v1/models" -TimeoutSec 5 | Out-Null }
  catch { Write-Host "STOP: no model server on port $p. Run scripts\workstation\2_models.ps1 first." -ForegroundColor Red; exit 1 }
}

$common = @("--video", $Video, "--out", $Out, "--site", $Site, "--camera-id", $CameraId, "--start-s", $StartS,
            "--vlm-base-url", "http://localhost:8081/v1", "--vlm-model", "qwen3-vl-2b")
if ($EndS -ge 0) { $common += @("--end-s", $EndS) }

Write-Host "`n== a. Plan" -ForegroundColor Cyan
& $px campus run @common --plan-only
if ($PlanOnly) { exit 0 }

if (-not $SkipLabelling) {
  Write-Host "`n== b. Automatic labelling run (resumable: run this script again to continue)" -ForegroundColor Cyan
  & $px campus run @common --start-time $StartTime
  if ($LASTEXITCODE -ne 0) { Write-Host "STOP: the labelling run failed. Run the script again to resume from the last finished window." -ForegroundColor Red; exit 1 }
}

Write-Host "`n== c. Live wall descriptions from this run" -ForegroundColor Cyan
$desc = Get-ChildItem -Path $Out -Recurse -Filter description.jsonl -ErrorAction SilentlyContinue |
        Where-Object { $_.FullName -match "machine" } | Sort-Object LastWriteTime | Select-Object -Last 1
if ($desc) {
  $rel = (Resolve-Path -Relative $desc.FullName) -replace '^\.\\', '' -replace '\\', '/'
  $yaml = Get-Content $Site -Raw
  $yaml = [regex]::Replace($yaml, '(?m)^\s*#?\s*descriptions_file:.*$', "  descriptions_file: $rel")
  Set-Content -Path $Site -Value $yaml -Encoding utf8
  Write-Host "  descriptions_file: $rel"
} else { Write-Host "  none found; the live wall runs without machine descriptions" -ForegroundColor Yellow }

Write-Host "`n== d. Web app on http://localhost:$Port (Ctrl+C to stop; identities persist across restarts)" -ForegroundColor Cyan
& $px serve --site $Site --port $Port
